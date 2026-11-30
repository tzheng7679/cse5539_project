import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache

from hybrid_cache import RecGemmaCache


def pass_uncached_tokens(
    model: PreTrainedModel, uncached_tokens: torch.Tensor, is_hybrid: bool, att_cache: DynamicCache
):
    """Caches tokens in model KV cache that have not been passed yet.

    This is primarily intended for the drafter model, if it needs to add verifier's bonus token or EOS token

    Parameters
    ----------
    model : PreTrainedModel
    uncached_tokens : torch.Tensor
        The tensor of **uncached** tokens. So `curr_ids` or equivalent should be sliced before passing in
    is_hybrid : bool
        Whether model is a hybrid; this determines if we have to go token by token, since RecurrentGemma erases when passing > 1 tokens at once
    att_cache : DynamicCache
        The attention block cache; (RecGemmaCache.att_cache, if hybrid)

    Returns
    -------
    _type_
        The output from the model after passing
    """  # noqa: E501
    model_out = None
    if is_hybrid and att_cache.get_seq_length() > 0:
        for i in range(uncached_tokens.shape[-1]):
            model_out = model(
                uncached_tokens[:, i : i + 1],
                use_cache=True,
                past_key_values=att_cache,
            )
    else:
        model_out = model(
            uncached_tokens,
            use_cache=True,
            past_key_values=att_cache,
        )
    return model_out


def get_new_tokens(
    tokenizer: PreTrainedTokenizer,
    end_of_turn_id: int,
    old_messages: list[dict[str, str]],
    new_message: dict[str, str],
):
    if len(old_messages) > 0:
        pre_prompt_ids: torch.Tensor = tokenizer.apply_chat_template(old_messages, return_tensors="pt")["input_ids"]  # type: ignore
        last_end_of_turn_idx = pre_prompt_ids.shape[-1] - (
            1 + torch.flip(pre_prompt_ids == end_of_turn_id, dims=(1,)).int().argmax()
        )
    else:
        last_end_of_turn_idx = 0
    prompt_added_ids: torch.Tensor = tokenizer.apply_chat_template(
        old_messages + [new_message],
        add_generation_prompt=True,
        return_tensors="pt",
    )["input_ids"][:, last_end_of_turn_idx:]  # type: ignore
    return prompt_added_ids


@torch.inference_mode()
def qualitative_speculative_generate_and_eval(
    turns: list[str],
    verifier: PreTrainedModel,
    drafter: PreTrainedModel,
    drafter_is_hybrid: bool,
    tokenizer: PreTrainedTokenizer,
    gamma: int,
    max_tokens: int,
    stop_token_str: str | None = None,
    stop_token_id: int | None = None,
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
    stop_token_str : str | None, optional
    stop_token_id : int | None, optional
        The ID of the token to stop generation at if encountered.
        Note, this isn't intended to account for EOS tokens, but rather end of turn tokens.
        RecurrentGemma-it seems to generate some EOS tokens, though I would guess that this
        won't have much of an effect on performance.
    include_stop_token : bool
        Because SOMEONE (gemma-1) uses <eos><end_of_turn> to end a turn. So include the token if needed.

    Returns
    -------
    - The generated tokens
    - Cycle-level data about acceptance rates, number of tokens drafted
    - Timing and memory usage data
    """
    if stop_token_str is None and stop_token_id is None:
        raise ValueError("Must pass stop_token_str or stop_token_id")
    elif stop_token_id is None:
        assert stop_token_id is str, "should be str after 'if' check above"
        stop_token_id = tokenizer.convert_tokens_to_ids(stop_token_str)
    HAS_TEMPLATE = tokenizer.chat_template is not None
    if include_stop_token and not HAS_TEMPLATE:
        raise ValueError("Will not include stop token in turn content if missing template")
    # for tracking where the end of turns is; this is always used, even w/ gemma-1 which uses <eos><end_of_turn>
    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    assert isinstance(end_of_turn_id, int), "<end_of_turn> should be single id"

    # collected data
    cycles_data = []
    """Data about drafting quality and changes in sequence length after each drafting round"""
    metadata = []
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
    drafter_tokens = torch.empty((5,), device=drafter.device, dtype=torch.long)
    """Tensor of the currently drafted tokens"""
    pre_content_len: int
    """The number of tokens that were present before starting any generation.
    Basically, this means all tokens up through the current turn's prompt"""
    first: bool
    """Whether we are on the first forward pass for the turn"""
    stop: bool
    """Whether to stop generation. This is triggered by hitting the token limit or a stop_token_id"""

    messages = []
    """The decoded messages; used to track the messages needed by tokenizer.apply_chat_template"""

    if drafter_is_hybrid:
        drafter_cache = RecGemmaCache(drafter, gamma)
        drafter_att_cache = drafter_cache.att_cache
    else:
        drafter_cache = DynamicCache()
        drafter_att_cache = drafter_cache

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

        # ====================================================================
        # START OF TURN
        # ====================================================================
        # which we immediately end if over token limit
        if curr_ids.shape[-1] >= max_tokens:
            break

        # prefill cache on first generation
        first = True
        # for if we get a EOT or EOS token
        stop = False

        # ====================================================================
        # TOKENIZATION
        # ====================================================================
        # get str for everything so far
        # if a chat model; all models I benchmark should have a template,
        # but I'm testing locally with gpt2, which does not have a template.
        # So add this check
        if HAS_TEMPLATE:
            # tokens that occur before the user prompt for the current turn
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

        # ==================================================================
        # START OF TURN DRAFTER PREFILL
        # ==================================================================
        drafter_out = pass_uncached_tokens(
            drafter,
            curr_ids[:, drafter_cache.get_seq_length() : max_tokens],
            drafter_is_hybrid,
            drafter_att_cache,
        )

        # record memory from prefill of drafter
        torch.cuda.synchronize()
        drafter_prefill_max_mem = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        # record prefill memory stats
        # drafter_cache = drafter_out.past_key_values
        while curr_ids.shape[-1] < max_tokens:
            # =====================================================================
            # DRAFTER_GENERATION
            # =====================================================================
            # get the first draft token from previous prefill/last round
            assert drafter_out is not None, (
                "Should not be none, since there are > 0 prompt tokens (or passed draft token)"
            )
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
            verifier_out = verifier(
                verifier_in,
                past_key_values=verifier_cache,
                use_cache=True,
            )
            if first:
                # measure peak prefill memory from verifier model
                # NOTE: this memory includes that from the prompt prefill, AND the first drafter pass.
                # This isn't very significant, but keep in mind if looking at granular memory usage
                torch.cuda.synchronize()
                verifier_prefill_max_mem = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            first = False

            # verifier tokens (length n_drafted_tokens + 1, because of bonus token at end)
            verifier_logits = verifier_out.logits[0, -n_drafted_tokens - 1 :, :]
            verifier_tokens = torch.argmax(verifier_logits, dim=-1)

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
                    drafter_is_hybrid,
                    drafter_att_cache,
                )

        # end while

        if HAS_TEMPLATE:
            messages.append(
                {
                    "role": "assistant",  # role = 'model' for gemma 1, but jinja template replaces 'assistant' w/ model
                    "content": tokenizer.decode(curr_ids[:, pre_content_len:])[0],
                }
            )

        # at end of turn, add metadata stats
        end_turn_event.record()
        torch.cuda.synchronize()
        generation_max_mem = torch.cuda.max_memory_allocated()
        turn_wall_time = start_turn_event.elapsed_time(end_turn_event)
        metadata.append(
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

    return curr_ids, cycles_data, metadata
