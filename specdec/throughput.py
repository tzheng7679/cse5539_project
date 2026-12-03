import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache

from specdec.hybrid_cache import RecGemmaCache
from specdec.specdec_hybrid import pass_uncached_tokens


@torch.inference_mode()
def throughput_speculative_generate_and_eval(
    prompt_str: str,
    verifier: PreTrainedModel,
    drafter: PreTrainedModel,
    drafter_is_hybrid: bool,
    tokenizer: PreTrainedTokenizer,
    gamma: int,
    max_tokens: int,
    min_tokens: int = 0,
    stop_token_str: str | None = None,
    stop_token_id: int | None = None,
    include_stop_token: bool = False,
):
    """Data for the throughput run. Intended to measure real-world speed of setup, at cost of not
    including granular measurements of drafting quality. So just records wall-time and # of generated
    tokens without overhead from metric-keeping and memory usage

    Parameters
    ----------
    prompt_str : str
        The prompt. Only single prompt since throughput doesn't have multi-turn data
    verifier : PreTrainedModel
    drafter : PreTrainedModel
    drafter_is_hybrid : bool
        Whether the drafter is a hybrid. So that this loop is reusable for both traditional and hybrid drafters
    tokenizer : PreTrainedTokenizer
    gamma : int
        Number of tokens to draft per cycle
    max_tokens : int
        Max tokens in context window
    min_tokens : int
        Minimum number of tokens we should generate.
        Empirically, Gemma 1/2's tokenizers convert prompts in the 8k token split to something a bit greater than 8k
        (like 8300, instead of the 8192 = 8K implied by the name).
        So, use this to say how many tokens we should generate for the prompt at minimum
        (truncating the prompt as needed to fit this).
    stop_token_str : str | None, optional
    stop_token_id : int | None, optional
        The ID of the token to stop generation at if encountered.
        Note, this isn't intended to account for EOS tokens, but rather end of turn tokens.
        RecurrentGemma-it seems to generate some EOS tokens, though I would guess that this
        won't have much of an effect on performance.
    include_stop_token : bool
        Because SOMEONE (gemma-1 family) uses <eos><end_of_turn> to end a turn.
        So include the token if needed, since we use <eos> as stop token
        (we use <eos> as the stop token as the model does not generate <end_of_turn> itself; only added by the template.

        tldr; set true for Gemma-1 or RecurrentGemma as verifier, false for Gemma-2 as verifier.
        For other models, probably should also be false.

    Returns
    -------
    - The generated tokens
    - Timing, n_tokens_generated, and memory usage data
    """
    # handle stop token marshalling
    if stop_token_str is None and stop_token_id is None:
        raise ValueError("Must pass stop_token_str or stop_token_id")
    elif stop_token_id is None:
        assert isinstance(stop_token_str, str), "should be str after 'if' check above"
        stop_token_id = tokenizer.convert_tokens_to_ids(stop_token_str)
    # for tracking where the end of turns is; this is always used, even w/ gemma-1 which uses <eos><end_of_turn>
    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    assert isinstance(end_of_turn_id, int), "<end_of_turn> should be single id"

    # check for template
    HAS_TEMPLATE = tokenizer.chat_template is not None
    if include_stop_token and not HAS_TEMPLATE:
        raise ValueError("Will not include stop token in turn content if missing template")

    # So that we can use every prompt, truncate the prompt if we cannot generate at least min_tokens
    # (i.e., assuming the model doesn't emit stop_token, we should be able to generate at least min_tokens)
    encoded_prompt: list[int] = tokenizer.encode(prompt_str, add_special_tokens=False)
    if HAS_TEMPLATE:
        n_tokens_wo_template = len(encoded_prompt)
        n_tokens_w_template = len(tokenizer.apply_chat_template([{"role": "user", "content": prompt_str}])["input_ids"])  # pyright: ignore[reportCallIssue, reportArgumentType]
        n_template_added_ids = n_tokens_w_template - n_tokens_wo_template

        r_bound = max_tokens - min_tokens - n_template_added_ids
    else:
        r_bound = max_tokens - min_tokens
    truncated_str: str = tokenizer.decode(encoded_prompt[:r_bound])  # type: ignore
    prompt_was_truncated = r_bound < len(encoded_prompt)

    torch.cuda.reset_peak_memory_stats()
    beginning_max_mem = torch.cuda.max_memory_allocated()

    curr_ids: torch.Tensor
    """What the currently accepted IDs are.
    So the only tokens in this are ones that have been accepted by the verifier
    or were part of the prompt/template)
    """
    drafter_tokens = torch.empty((gamma,), device=drafter.device, dtype=torch.long)
    """Tensor of the currently drafted tokens"""
    prompt_ids_len: int
    """The number of tokens that were present before starting any generation.
    Basically, this means all tokens up through the current turn's prompt"""
    stop: bool = False
    """Whether to stop generation. This is triggered by hitting the token limit or a stop_token_id"""

    if drafter_is_hybrid:
        drafter_cache = RecGemmaCache(drafter, gamma)
        drafter_att_cache = drafter_cache.att_cache
    else:
        drafter_cache = DynamicCache(config=drafter.config)
        drafter_att_cache = drafter_cache
        drafter_cache.activate_past_recording()

    verifier_cache = DynamicCache(config=verifier.config)
    verifier_cache.activate_past_recording()

    print("starting generation")

    # ====================================================================
    # PRE-TURN SETUP
    # ====================================================================
    # reset peak memory stats before recording them
    # this one might not be set if we're at the max tokens bound

    # record start of turn time
    start_gen_event = torch.cuda.Event(enable_timing=True)
    end_gen_event = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_gen_event.record()

    # ====================================================================
    # TOKENIZATION
    # ====================================================================
    # get str for everything so far
    # if a chat model; all models I benchmark should have a template,
    # but I'm testing locally with gpt2, which does not have a template.
    # So add this check
    if HAS_TEMPLATE:
        # if prompt will end up too long to fit in model (e.g., prompt > 8192 token length w/o rope, 16384 w/ rope)
        # truncate prompt so that we can still get something for the prompt
        curr_ids: torch.Tensor = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": truncated_str,  # type: ignore
                }
            ],
            return_tensors="pt",
            add_generation_prompt=True,
        )["input_ids"].to(verifier.device)  # type: ignore
    else:
        curr_ids = tokenizer.encode(
            prompt_str,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(verifier.device)  # type: ignore
    prompt_ids_len = curr_ids.shape[-1]

    # ==================================================================
    # START OF TURN DRAFTER PREFILL
    # ==================================================================
    drafter_out = pass_uncached_tokens(
        drafter,
        curr_ids[:, drafter_cache.get_seq_length() : max_tokens],
        drafter_cache,
    )

    # record prefill memory stats
    # drafter_cache = drafter_out.past_key_values
    while curr_ids.shape[-1] < max_tokens:
        # =====================================================================
        # DRAFTER_GENERATION
        # =====================================================================
        # get the first draft token from previous prefill/last round
        assert drafter_out is not None, "Should not be none, since there are > 0 prompt tokens (or passed draft token)"
        torch.argmax(drafter_out.logits[-1, -1], out=drafter_tokens[0])

        # we can only draft `remaining_tokens` more tokens, before we run out of context length
        # (accounting for the already drafted token)
        remaining_tokens = max_tokens - curr_ids.shape[-1] - 1
        # then we can only draft up to gamma - 1 more tokens, or remaining tokens if less
        max_draft_tokens = min(gamma - 1, remaining_tokens)
        # and only draft `gamma - 1` more since we already have 1 draft candidate
        n_drafted_tokens = 1
        for prev_draft_token_idx in range(max_draft_tokens):
            prev_draft_token = drafter_tokens[None, prev_draft_token_idx : prev_draft_token_idx + 1]
            if prev_draft_token == stop_token_id:
                break

            if drafter_is_hybrid:
                drafter_cache.save_rec_states()  # type: ignore
            drafter_out = drafter(
                prev_draft_token,
                past_key_values=drafter_att_cache,
                use_cache=True,
            )
            # NOTE: THIS is greedy sampling
            torch.argmax(drafter_out.logits[0, -1, :], dim=-1, out=drafter_tokens[prev_draft_token_idx + 1])
            n_drafted_tokens += 1

        # =====================================================================
        # VERIFICATION
        # =====================================================================
        # if first pass of turn, then pass turn prompt
        # otherwise, pass verifier token that still needs forward pass, and the drafted tokens
        # The verifier evaluates the current + drafted tokens
        verifier_in = torch.concat(
            (
                curr_ids[:, verifier_cache.get_seq_length() :],
                drafter_tokens[:n_drafted_tokens].unsqueeze(0),  # add dummy batch dimension to match curr_ids
            ),
            dim=-1,
        )
        verifier_out = pass_uncached_tokens(
            verifier,
            verifier_in,
            verifier_cache,
            n_drafted_tokens + 1,
        )
        assert verifier_out is not None, "should be at > 0 tokens passed"
        # verifier tokens (length n_drafted_tokens + 1, because of bonus token at end)
        assert verifier_out.logits.shape[1] == n_drafted_tokens + 1, "Should be this after passing logits_to_keep"
        verifier_tokens = torch.argmax(verifier_out.logits[0], dim=-1)

        # =====================================================================
        # 3: Exact Greedy Verification & Metric Tagging
        # =====================================================================
        # check which of the tokens from the drafter match the verifier (eq)
        eq = drafter_tokens[:n_drafted_tokens] == verifier_tokens[:-1]  # exclude verifier-only token at end
        n_matching_tokens = n_drafted_tokens if eq.all() else eq.int().argmin()
        matching_tokens = drafter_tokens[:n_matching_tokens]

        # only add verifier correction/bonus token if
        # - last accepted draft token is not EOS
        # - we have the room for it
        # makes sure that we don't accept another token if we accept an EOS
        # this only matters if all drafted tokens are accepted (since EOS is always at end of draft sequence)
        # but written like this for simplicity
        n_accepted_draft_tokens: int  # number of tokens from draft block to accept

        stop_token_offset = 1 if include_stop_token else 0
        """include 1 extra token (i.e., the stop token) if wanted"""

        if n_matching_tokens > 0 and matching_tokens[-1] == stop_token_id:
            stop = True

            accepted_tokens = matching_tokens[: matching_tokens.shape[-1] - 1 + stop_token_offset]
            # same as n_matching_tokens UNLESS we accepted an EOS token; then it is `n_matching_tokens - 1`
            n_accepted_draft_tokens = accepted_tokens.shape[-1]
        # check that we should add the verifier token
        elif curr_ids.shape[-1] + n_matching_tokens >= max_tokens:
            stop = True
            assert curr_ids.shape[-1] + n_matching_tokens <= max_tokens, (
                "we will never have more matching tokens than remaining tokens"
            )
            accepted_tokens = matching_tokens
            n_accepted_draft_tokens = accepted_tokens.shape[-1]
        else:
            # add verifier token at end otherwise, unless it is EOT/EOS
            if verifier_tokens[n_matching_tokens] == stop_token_id:
                stop = True
                accepted_tokens = drafter_tokens[: n_matching_tokens + stop_token_offset]
                n_accepted_draft_tokens = accepted_tokens.shape[-1]
            else:
                # what should happen most of the time
                # accept some draft tokens, reject >= 1
                accepted_tokens = torch.cat(
                    (
                        drafter_tokens[:n_matching_tokens],
                        verifier_tokens[n_matching_tokens : n_matching_tokens + 1],
                    ),
                    dim=-1,
                )
                n_accepted_draft_tokens = int(n_matching_tokens)

        # The verified tokens produced this round
        curr_ids = torch.cat((curr_ids, accepted_tokens.unsqueeze(0)), dim=-1)  # accepted_tokens is 1d, so add dim

        # =====================================================================
        # KV CACHE ROLLBACK
        # =====================================================================
        # roll back cache by number of rejected tokens;
        n_rejected = n_drafted_tokens - n_accepted_draft_tokens
        drafter_cache.crop(min(0, -n_rejected + 1))  # type: ignore
        verifier_cache.crop(min(0, -n_rejected))  # type: ignore


        if stop:
            break

        # if last token is eos, we're done
        if not stop and curr_ids.shape[-1] < max_tokens:
            # update drafter cache, and pass through the bonus token (+1) if accepted
            # do bonus token separately: gemma's configured to reset its entire state if you pass more than 1 token
            drafter_cache_size = drafter_cache.get_seq_length()
            assert drafter_cache_size < curr_ids.shape[-1], "Should have to pass at least verifier token"
            drafter_out = pass_uncached_tokens(
                drafter,
                curr_ids[:, drafter_cache_size:],
                drafter_att_cache,
            )
    # end while

    # at end of turn, add metadata stats
    end_gen_event.record()
    print("Finished generating")
    torch.cuda.synchronize()
    generation_max_mem = torch.cuda.max_memory_allocated()
    wall_time = start_gen_event.elapsed_time(end_gen_event)
    data = {
        "beginning_max_memory_usage": beginning_max_mem,
        "end_max_memory_usage": generation_max_mem,
        "n_prompt_ids": prompt_ids_len,
        "prompt_truncated": prompt_was_truncated,
        "n_generated_tokens": int(curr_ids.shape[-1] - prompt_ids_len),
        "turn_wall_time": wall_time,
    }

    # clear memory from caches
    del drafter_cache
    del verifier_cache

    return curr_ids, data
