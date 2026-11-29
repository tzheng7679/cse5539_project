import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache

from hybrid_cache import RecGemmaCache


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
        STOP_TOKEN_ID = tokenizer.convert_tokens_to_ids(stop_token_str)
    else:
        STOP_TOKEN_ID = stop_token_id
    HAS_TEMPLATE = tokenizer.chat_template is not None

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
    prefill_start_idx = 0
    """The index of the first token that we need to prefill at the start of a turn"""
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
            if len(messages) == 0:
                # for first turn, start with very first token
                prefill_start_idx = 0
            else:
                # on other turns
                # get the current chat string and find where the last stop token is in the ids
                # (i.e., where the model ended its last turn)
                # for gemma, this will just be the index of the last EOT token, which is the first non-filled token
                pre_prompt_ids: torch.Tensor = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=False,
                    return_tensors="pt",
                )["input_ids"]  # type: ignore
                prefill_start_idx = (
                    pre_prompt_ids.shape[-1] - 1 - torch.flip(pre_prompt_ids == stop_token_id, dims=(1,)).int().argmax()
                )

            messages.append({"role": "user", "content": turn_str})
            prompt_added_ids: torch.Tensor = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )["input_ids"][:, prefill_start_idx:].to(verifier.device)  # type: ignore
        else:
            prefill_start_idx = curr_ids.shape[-1]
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
        # if turn 0, we can just regular prefill; if not first turn, then we need to go token by token to prefill for
        # the turn, since the state and cache will always be overridden if you pass > 1 token
        if turn_num == 0:
            drafter_out = drafter(
                # get the last previously generated token, plus whatever tokens we just added
                curr_ids[:, prefill_start_idx:],
                use_cache=True,
                past_key_values=drafter_att_cache,
            )
        else:
            drafter_out = None
            for idx in range(prompt_added_ids.shape[-1]):
                drafter_out = drafter(
                    # get the last previously generated token, plus whatever tokens we just added
                    prompt_added_ids[:, idx:idx+1],
                    use_cache=True,
                    past_key_values=drafter_att_cache,
                )
            if drafter_out is None:
                raise ValueError(f"Did not pass in any tokens during turn {turn_num} prefill")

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
            prev_draft_token_idx = 0
            torch.argmax(drafter_out.logits[prev_draft_token_idx, -1], out=drafter_tokens[prev_draft_token_idx])

            # we can only draft `remaining_tokens` more tokens, before we run out of context length
            # (accounting for the already drafted token)
            remaining_tokens = max_tokens - curr_ids.shape[-1] - 1
            # then we can only draft up to gamma - 1 more tokens, or remaining tokens if less
            max_draft_tokens = min(gamma - 1, remaining_tokens)
            # and only draft `gamma - 1` more since we already have 1 draft candidate
            n_drafted_tokens = 1
            for prev_draft_token_idx in range(max_draft_tokens):
                prev_draft_token = drafter_tokens[None, prev_draft_token_idx : prev_draft_token_idx + 1]
                if prev_draft_token == STOP_TOKEN_ID:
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
            first_unverified_logit_index = prefill_start_idx if first else -1
            # The verifier evaluates the current + drafted tokens
            verifier_in = torch.concat(
                (
                    curr_ids[:, first_unverified_logit_index:],
                    drafter_tokens.unsqueeze(0),  # add dummy batch dimension to match curr_ids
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
            verifier_new_logits = verifier_out.logits[0, -n_drafted_tokens - 1 :, :]
            verifier_tokens = torch.argmax(verifier_new_logits, dim=-1)

            # =====================================================================
            # 3: Exact Greedy Verification & Metric Tagging
            # =====================================================================
            # check which of the tokens from the drafter match the verifier (eq)
            eq = drafter_tokens[:n_drafted_tokens] == verifier_tokens[:-1]  # exclude verifier-only token at end
            n_matching_tokens = n_drafted_tokens if eq.all() else eq.int().argmin()

            # only add verifier correction/bonus token if
            # - last accepted draft token is not EOS
            # - we have the room for it
            # makes sure that we don't accept another token if we accept an EOS
            # this only matters if all drafted tokens are accepted (since EOS is always at end of draft sequence)
            # but written like this for simplicity

            # don't add eos/eot to end of tokens;
            n_accepted_draft_tokens: int  # number of tokens from draft block to accept
            stop_token_offset = 0 if HAS_TEMPLATE else 1
            if n_matching_tokens > 0 and drafter_tokens[n_matching_tokens - 1] == STOP_TOKEN_ID:
                stop = True
                accepted_tokens = drafter_tokens[: n_matching_tokens - 1 + stop_token_offset]
                # same as n_matching_tokens UNLESS we accepted an EOS token; then it is `n_matching_tokens - 1`
                n_accepted_draft_tokens = accepted_tokens.shape[-1]
            # check that we should add the verifier token
            elif curr_ids.shape[-1] + n_matching_tokens >= max_tokens:
                # we can just slice to end of n_matching_tokens
                # we will never have enough matching to go past limit
                accepted_tokens = drafter_tokens[:n_matching_tokens]
                n_accepted_draft_tokens = accepted_tokens.shape[-1]
            else:
                # add verifier token at end otherwise, unless it is EOT/EOS
                if verifier_tokens[n_matching_tokens] == STOP_TOKEN_ID:
                    stop = True
                    accepted_tokens = drafter_tokens[: n_matching_tokens + stop_token_offset]
                    n_accepted_draft_tokens = accepted_tokens.shape[-1]
                else:
                    accepted_tokens = torch.cat(
                        (
                            drafter_tokens[:n_matching_tokens],
                            verifier_tokens[n_matching_tokens : n_matching_tokens + 1],
                        ),
                        dim=-1,
                    )
                    n_accepted_draft_tokens = accepted_tokens.shape[-1] - 1

            # The verified tokens produced this round
            curr_ids = torch.cat((curr_ids, accepted_tokens.unsqueeze(0)), dim=-1) # accepted_tokens is 1d, so add dim

            # =====================================================================
            # KV CACHE ROLLBACK
            # =====================================================================
            # roll back cache by number of rejected tokens;
            n_rejected = n_drafted_tokens - n_accepted_draft_tokens
            drafter_cache.crop(min(0, -n_rejected + 1))  # type: ignore
            verifier_cache.crop(min(0, -n_rejected))  # type: ignore

            # if last token is eos, we're done
            if not stop and curr_ids.shape[-1] < max_tokens:
                # update drafter cache, and pass through the bonus token (+1) if accepted
                # do bonus token separately: gemma's configured to reset its entire state if you pass more than 1 token
                if n_rejected == 0:
                    drafter_out = drafter(
                        curr_ids[:, -2:-1],
                        past_key_values=drafter_att_cache,
                        use_cache=True,
                    )
                drafter_out = drafter(
                    curr_ids[:, -1:],
                    past_key_values=drafter_att_cache,
                    use_cache=True,
                )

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

            # if last token is eos, we're done
            if stop:
                break
        # end while

        prefill_start_idx = curr_ids.shape[-1]
        if HAS_TEMPLATE:
            messages.append(
                {
                    "role": "assistant",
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
