import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache

from specdec.shared import (
    ModelStr,
    draft_remaining_tokens,
    get_drafter_cache,
    get_new_tokens,
    marshall_end_tokens,
    match_tokens,
    pass_uncached_tokens,
    verify_tokens,
)


@torch.inference_mode()
def qualitative_speculative_generate_and_eval(
    turns: list[str],
    verifier: PreTrainedModel,
    drafter: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    gamma: int,
    max_tokens: int,
    drafter_type: ModelStr,
    stop_token: str | int,
    eot_token: str | int | None,
    include_stop_token: bool = False,
):
    """Data for qualitative split. This does not include high-quality turn-to-turn timings
    but does include some memory measurements and acceptance stats.

    Parameters
    ----------
    turns : list[str]
        The list of turns (i.e., prompt for each user turn)
    verifier : PreTrainedModel
    drafter : PreTrainedModel
    drafter_is_hybrid : bool
        Whether the drafter is a hybrid. So that this loop is reusable for both traditional and hybrid drafters
    tokenizer : PreTrainedTokenizer
    gamma : int
        Number of tokens to draft per cycle
    max_tokens : int
        Max tokens in context window
    stop_token: str | int | None, optional
        The token to stop generation at if encountered. Concretely, this is
        - `<eos>` for gemma1 & recurrentgemma
        - `<end_of_turn>` for gemma2
        - `<|endoftext|>` for pythia/mamba

        I.e., this is the `endoftext` token when the model uses `endoftext`/`endofsequence` to end a turn
        (like with Gemma-1, which uses `<eos><end_of_turn>` to terminate a turn; since <eos> is first,
        pass just <eos> for this)

        If the model uses just `<end_of_turn>` to stop a turn (just Gemma-2), then pass `<end_of_turn>`.
    eot_token : str | int | None
        The ID of the token marking the end of turn. This can be the same as `stop_token`, since Gemma-2 and
        Mamba/Pythia share the same stop and eot tokens (`<end_of_turn>` and `<|endoftext|>`, respectively).
        
        If not using a chat model, then can be none.
    include_stop_token : bool
        Because SOMEONE (gemma-1/recurrentgemma) uses <eos><end_of_turn> to end a turn. So include the <eos> if needed,
        since it won't be added by the chat template.

    Returns
    -------
    - The generated tokens
    - Cycle-level data about acceptance rates, number of tokens drafted
    - Timing and memory usage data
    """
    stop_token_id, end_of_turn_id = marshall_end_tokens(tokenizer, stop_token, eot_token)

    # check for template
    HAS_TEMPLATE = tokenizer.chat_template is not None
    if HAS_TEMPLATE and end_of_turn_id is None:
        raise ValueError("No <eot> token given when tokenizer has chat template")
    if include_stop_token and not HAS_TEMPLATE:
        raise ValueError("Will not include stop token in turn content if missing template")

    # collected data
    cycles_data = []
    """Data about drafting quality and changes in sequence length after each drafting round"""
    perf_data = []
    """Data about memory usage and wall time, for the variables below.
    generally on a turn by turn basis, rather than round-by-round like cycles_data"""
    verifier_prefill_max_mem = None
    drafter_prefill_max_mem: int
    generation_max_mem: int

    curr_ids = torch.empty((1, 0), device=verifier.device, dtype=torch.long)
    """What the currently accepted IDs are.
    So the only tokens in this are ones that have been accepted by the verifier
    or were part of the prompt/template)
    """
    drafter_tokens = torch.empty((gamma,), device=drafter.device, dtype=torch.long)
    """Tensor of the currently drafted tokens"""
    pre_content_len: int
    """The number of tokens that were present before starting any generation.
    Basically, this means all tokens up through the current turn's prompt"""
    first: bool
    """Whether we are on the first forward pass for the turn"""

    messages = []
    """The decoded messages; used to track the messages needed by tokenizer.apply_chat_template"""

    drafter_cache = get_drafter_cache(drafter=drafter, drafter_type=drafter_type, gamma=gamma)
    verifier_cache = DynamicCache()
    verifier_cache.activate_past_recording()

    for turn_num, turn_str in enumerate(turns):
        # ====================================================================
        # PRE-TURN SETUP
        # ====================================================================
        # reset peak memory stats before recording them
        torch.cuda.reset_peak_memory_stats()
        beginning_max_mem = torch.cuda.max_memory_allocated()
        # this one might not be set if we're at the max tokens bound

        # record start of turn time
        start_turn_event = torch.cuda.Event(enable_timing=True)
        end_turn_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_turn_event.record()

        # =================================================================
        # START OF TURN
        # =================================================================
        # which we immediately end if over token limit
        if curr_ids.shape[-1] >= max_tokens:
            break

        # record memory usage on first turn
        first = True

        # =================================================================
        # TOKENIZATION
        # =================================================================
        # get str for everything so far
        # if a chat model; all models I benchmark should have a template,
        # but I'm testing locally with gpt2, which does not have a template.
        # So add this check
        if HAS_TEMPLATE:
            # tokens that occur before the user prompt for the current turn
            assert end_of_turn_id is not None, "since we already check this earlier"
            new_message = {"role": "user", "content": turn_str}
            prompt_added_ids = get_new_tokens(tokenizer, end_of_turn_id, messages, new_message).to(verifier.device)
            messages.append(new_message)
        else:
            prompt_added_ids = tokenizer.encode(
                turn_str,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(verifier.device)  # type: ignore

        curr_ids = torch.concat((curr_ids, prompt_added_ids), dim=-1)
        pre_content_len = curr_ids.shape[-1]
        # ===========================================================
        # START OF TURN DRAFTER PREFILL
        # ===========================================================
        drafter_out = pass_uncached_tokens(
            drafter,
            curr_ids[:, drafter_cache.get_seq_length() : max_tokens],
            cache=drafter_cache,
            model_type=drafter_type,
            logits_to_keep=1,
        )

        # record memory from prefill of drafter
        torch.cuda.synchronize()
        drafter_prefill_max_mem = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        # speculative decoding loop for this turn
        while curr_ids.shape[-1] < max_tokens:
            # =======================================================
            # DRAFTER_GENERATION
            # =======================================================
            # get the first draft token from previous prefill/last round
            assert drafter_out is not None and drafter_out.logits is not None, (
                "Should not be none, since there are > 0 prompt tokens (or passed draft token)"
            )
            # we can only draft `remaining_tokens` more tokens, before we run out of context length
            # (accounting for the already drafted token)
            remaining_tokens = max_tokens - curr_ids.shape[-1] - 1
            # then we can only draft up to gamma - 1 more tokens, or remaining tokens if less
            remaining_draft_tokens = min(gamma - 1, remaining_tokens)
            drafter_out, n_drafted_tokens = draft_remaining_tokens(
                drafter=drafter,
                drafter_type=drafter_type,
                prev_drafter_logits=drafter_out.logits,
                drafter_tokens=drafter_tokens,
                drafter_cache=drafter_cache,
                stop_token_id=stop_token_id,
                remaining_draft_tokens=remaining_draft_tokens,
            )

            # =======================================================
            # VERIFICATION
            # =======================================================
            # if first pass of turn, this will pass turn prompt
            # otherwise, just passes verifier token that still needs forward pass, and the drafted tokens
            verifier_tokens = verify_tokens(verifier, curr_ids, drafter_tokens, verifier_cache, n_drafted_tokens)

            # record memory usage for first run
            if first:
                # measure peak prefill memory from verifier model
                # NOTE: this memory includes that from the prompt prefill, AND the first drafter pass.
                # This isn't very significant, but keep in mind if looking at granular memory usage
                torch.cuda.synchronize()
                verifier_prefill_max_mem = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            first = False

            # =======================================================
            # GET/APPEND ACCEPTED TOKENS
            # =======================================================
            # check which of the tokens from the drafter match the verifier (eq)
            accepted_tokens, stop, n_matching_tokens, n_accepted_draft_tokens = match_tokens(
                drafter_tokens=drafter_tokens,
                verifier_tokens=verifier_tokens,
                n_curr_ids=curr_ids.shape[-1],
                n_drafted_tokens=n_drafted_tokens,
                stop_token_id=stop_token_id,
                include_stop_token=include_stop_token,
                max_tokens=max_tokens,
            )

            # The verified tokens produced this round
            curr_ids = torch.cat((curr_ids, accepted_tokens.unsqueeze(0)), dim=-1)  # accepted_tokens is 1d, so add dim

            # =====================================================================
            # KV CACHE ROLLBACK
            # =====================================================================
            # roll back cache by number of rejected tokens;
            n_rejected = n_drafted_tokens - n_accepted_draft_tokens
            drafter_cache.crop(min(0, -n_rejected + 1))
            verifier_cache.crop(min(0, -n_rejected))

            # =====================================================================
            # METRICS
            # =====================================================================
            cycles_data.append(
                {
                    "round": len(cycles_data),
                    "turn": turn_num,
                    "n_drafted_tokens": n_drafted_tokens,
                    "n_accepted_tokens": int(n_matching_tokens),
                    "n_added_tokens": accepted_tokens.shape[-1],
                    "len_pre_round": curr_ids.shape[-1] - accepted_tokens.shape[-1],
                    "len_post_round": curr_ids.shape[-1],
                }
            )

            # set earlier; true if
            # - we are past max tokens after last round, or
            # - we accepted a stop token
            if stop:
                break
            elif curr_ids.shape[-1] < max_tokens:
                # update drafter cache, and pass through the bonus token (+1) if accepted
                # do bonus token separately: gemma's configured to reset its entire state if you pass more than 1 token
                drafter_cache_size = drafter_cache.get_seq_length()
                assert drafter_cache_size < curr_ids.shape[-1], "Should have to pass at least verifier token"
                drafter_out = pass_uncached_tokens(
                    drafter,
                    curr_ids[:, drafter_cache_size:],
                    model_type=drafter_type,
                    cache=drafter_cache,
                    logits_to_keep=1,
                )
        # end while

        # then after turn is over, convert generated tokens to message for chat template
        if HAS_TEMPLATE:
            messages.append(
                {
                    # role = 'model' for gemma 1, but jinja template replaces 'assistant' w/ 'model'
                    "role": "assistant",
                    "content": tokenizer.decode(curr_ids[:, pre_content_len:])[0],
                }
            )

        # at end of turn, add metadata stats
        end_turn_event.record()
        torch.cuda.synchronize()
        generation_max_mem = torch.cuda.max_memory_allocated()
        turn_wall_time = start_turn_event.elapsed_time(end_turn_event)

        perf_data.append(
            {
                "turn_num": turn_num,
                "beginning_max_memory_usage": beginning_max_mem,
                "drafter_prefill_max_memory_usage": drafter_prefill_max_mem,
                "verifier_prefill_max_memory_usage": verifier_prefill_max_mem,
                "generation_max_memory_usage": generation_max_mem,
                "turn_wall_time": turn_wall_time,
            }
        )

    # clear memory from caches
    drafter_cache = None
    verifier_cache = None

    return curr_ids, cycles_data, perf_data
