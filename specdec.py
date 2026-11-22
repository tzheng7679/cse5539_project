import torch
from transformers.cache_utils import DynamicCache


@torch.inference_mode()
def qualitative_transformer_speculative_generate_and_eval(
    turns: list[str],
    verifier,
    drafter,
    tokenizer,
    gamma: int,
    max_tokens: int,
    stop_token_str: str | None = None,
    stop_token_id: int | None = None,
    device: str = "cuda",
):
    """Data for qualitative split. This does not include high-quality turn-to-turn timings, but does include some memory measurements and acceptance stats.

    Parameters
    ----------
    turns : list[str]
        The prompts of each turn to pass to the model
    verifier
    drafter
    tokenizer
    gamma : int
        The maximum number of drafted tokens at each cycle. Usually, will draft `gamma` tokens, but may be less so that we don't go over `max_tokens`
    max_tokens : int
        The max tokens to put in the sequence
    device : str, optional
        _description_, by default "cuda"

    Returns
    -------
    _type_
        _description_
    """
    if stop_token_str is None and stop_token_id is None:
        raise ValueError("Must pass stop_token_str or stop_token_id")
    elif stop_token_id is None:
        STOP_TOKEN_ID = tokenizer.convert_tokens_to_ids(stop_token_str)
    else:
        STOP_TOKEN_ID = stop_token_id
    HAS_TEMPLATE = tokenizer.chat_template is not None

    cycles_data = []
    metadata = []

    messages = []
    prev_str_len = 0
    """How long the string was since the last apply_chat_template call"""

    drafter_cache = DynamicCache()
    drafter_cache.activate_past_recording()
    verifier_cache = DynamicCache()
    verifier_cache.activate_past_recording()
    # Explicitly initialize position 0 with exactly one BOS if the model family uses one
    curr_ids = torch.empty((1, 0), device=device, dtype=torch.long)

    for turn_num, turn in enumerate(turns):
        # reset peak memory stats before recording them
        torch.cuda.reset_peak_memory_stats()
        beginning_max_mem = torch.cuda.max_memory_allocated()

        # record start of turn time
        start_turn_event = torch.cuda.Event(enable_timing=True)
        end_turn_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_turn_event.record()

        if curr_ids.shape[-1] >= max_tokens:
            break

        # prefill cache on first generation
        first = True
        # for if we get a EOT or EOS token
        stop = False

        if HAS_TEMPLATE:
            messages.append({"role": "user", "content": turn})

        # ====================================================================
        # TOKENIZATION
        # ====================================================================
        # record length before adding prompt tokens
        # used later when prefilling drafter/verifier
        pre_template_and_prompt_len = curr_ids.shape[-1]

        # get str for everything so far
        # if a chat model; all models I benchmark should have a template, but I'm testing locally with gpt2, which does not have a template. So add this check
        if HAS_TEMPLATE:
            curr_str = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            template_and_prompt_ids = tokenizer.encode(
                curr_str[prev_str_len:], add_special_tokens=False, return_tensors="pt"
            ).to(device)
        else:
            template_and_prompt_ids = tokenizer.encode(
                turn, add_special_tokens=False, return_tensors="pt"
            ).to(device)

        curr_ids = torch.concat((curr_ids, template_and_prompt_ids), dim=-1)
        pre_content_ids_len = curr_ids.shape[-1]

        # ==================================================================
        # DRAFTER PREFILL
        # ==================================================================
        drafter_out = drafter(
            # get the last previously generated token, plus whatever tokens we just added
            curr_ids[:, max(pre_template_and_prompt_len - 1, 0) :],
            use_cache=True,
            past_key_values=drafter_cache,
        )

        # record memory for prefill of drafter
        torch.cuda.synchronize()
        drafter_prefill_max_mem = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        # record prefill memory stats
        # drafter_cache = drafter_out.past_key_values
        while curr_ids.shape[-1] < max_tokens:
            # =====================================================================
            # DRAFTER_GENERATION
            # =====================================================================
            # get the first draft token, which we can already get because of the prefill
            drafted_tokens = [torch.argmax(drafter_out.logits[:, -1:, :], dim=-1)]
            next_drafter_token = drafted_tokens[-1]

            # we can only draft `remaining_tokens` more tokens, before we run out of context length
            remaining_tokens = max_tokens - curr_ids.shape[-1] - 1
            # and only draft `gamma - 1` more since we already have 1 draft candidate
            for _ in range(min(gamma - 1, remaining_tokens)):
                if next_drafter_token == STOP_TOKEN_ID:
                    break

                drafter_out = drafter(
                    next_drafter_token,
                    past_key_values=drafter_cache,
                    use_cache=True,
                )
                next_drafter_token = torch.argmax(
                    drafter_out.logits[:, -1:, :], dim=-1
                )  # NOTE: THIS is greedy sampling

                drafted_tokens.append(next_drafter_token)

            draft_block = torch.cat(drafted_tokens, dim=-1)
            n_drafted_tokens = draft_block.shape[-1]

            # =====================================================================
            # VERIFICATION
            # =====================================================================
            # if first pass of turn, then pass turn prompt
            # otherwise, pass verifier token that still needs forward pass, and the drafted tokens
            if first:
                first_unverified_logit_index = max(pre_template_and_prompt_len - 1, 0)
            else:
                first_unverified_logit_index = -1
            # The verifier evaluates the current + drafted tokens
            verifier_in = torch.concat(
                (
                    curr_ids[:, first_unverified_logit_index:],
                    draft_block,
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
                # NOTE: this memory includes that from the prompt prefill, AND the first drafter pass. This isn't very significant, but keep in mind if looking at granular memory usage
                torch.cuda.synchronize()
                verifier_prefill_max_mem = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            first = False

            # verifier tokens (length n_drafted_tokens + 1, because of bonus token at end)
            verifier_new_logits = verifier_out.logits[:, -n_drafted_tokens - 1 :, :]
            verifier_tokens = torch.argmax(verifier_new_logits, dim=-1)

            # =====================================================================
            # 3: Exact Greedy Verification & Metric Tagging
            # =====================================================================
            # check which of the tokens from the drafter match the verifier (eq)
            eq = (
                draft_block == verifier_tokens[:, :-1]
            )  # exclude verifier-only token at end
            n_matching_tokens = n_drafted_tokens if eq.all() else eq.int().argmin()

            # only add verifier correction/bonus token if last accepted draft token is not EOS, and we have the room for it
            # makes sure that we don't accept another token if we accept an EOS
            # this only matters if all drafted tokens are accepted (since EOS is always at end of draft sequence)
            # but written like this for simplicity

            # don't add eos/eot to end of tokens;
            if (
                n_matching_tokens > 0
                and draft_block[0, n_matching_tokens - 1] == STOP_TOKEN_ID
            ):
                stop = True
                accepted_tokens = draft_block[:, : n_matching_tokens - 1]
                # same as n_matching_tokens UNLESS we accepted an EOS token; then it is `n_matching_tokens - 1`
                n_accepted_draft_tokens = accepted_tokens.shape[-1]
            # check that we should add the verifier token
            elif curr_ids.shape[-1] + n_matching_tokens >= max_tokens:
                # we can just slice to end of n_matching_tokens, since we will never have enough matching to go past limit
                accepted_tokens = draft_block[:, :n_matching_tokens]
                n_accepted_draft_tokens = accepted_tokens.shape[-1]
            else:
                # add verifier token at end otherwise, unless it is EOT/EOS
                if verifier_tokens[:, n_matching_tokens] == STOP_TOKEN_ID:
                    stop = True
                    accepted_tokens = draft_block[:, :n_matching_tokens]
                    n_accepted_draft_tokens = accepted_tokens.shape[-1]
                else:
                    accepted_tokens = torch.cat(
                        (
                            draft_block[:, :n_matching_tokens],
                            verifier_tokens[
                                :, n_matching_tokens : n_matching_tokens + 1
                            ],
                        ),
                        dim=-1,
                    )
                    n_accepted_draft_tokens = accepted_tokens.shape[-1] - 1

            # The verified tokens produced this round
            curr_ids = torch.cat([curr_ids, accepted_tokens], dim=-1)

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
                drafter_out = drafter(
                    curr_ids[:, -1 - (1 if n_rejected == 0 else 0) :],
                    past_key_values=drafter_cache,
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

        # record how long string is now, so we can subtract this from the templated string on the next turn, and see what tokens we need to prefill
        if HAS_TEMPLATE:
            messages.append(
                {
                    "role": "assistant",
                    "content": tokenizer.decode(curr_ids[:, pre_content_ids_len:])[0],
                }
            )
            prev_str_len = len(
                tokenizer.decode(curr_ids)[0].rstrip()
            )  # strip, since apply_chat_template will strip too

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
                "verifier_prefill_max_memory_usage": verifier_prefill_max_mem,  # type: ignore
                "generation_max_memory_usage": generation_max_mem,
                "turn_wall_time": turn_wall_time,
            }
        )

    # clear memory from caches
    drafter_cache = None
    verifier_cache = None

    return curr_ids, cycles_data, metadata
