import time
from typing import Any

import pandas as pd
import torch
import transformers
from transformers.cache_utils import DynamicCache


@torch.inference_mode()
def transformer_speculative_generate_and_eval(
    turns: list[str],
    verifier,
    drafter,
    tokenizer,
    gamma: int = 5,
    max_tokens: int = 1028,
    device: str = "cuda",
):
    """Data for qualitative split"""
    cycles_data = []
    drafter_cache = DynamicCache()
    verifier_cache = DynamicCache()
    curr_ids = tokenizer.encode("", return_tensors="pt").to(device)

    start_time = time.perf_counter()

    for turn_num, turn in enumerate(turns):
        if curr_ids.shape[-1] >= max_tokens:
            break
        # prefill cache on first generation
        first = True
        turn_ids = tokenizer.encode(
            turn, add_special_tokens=False, return_tensors="pt"
        ).to(device)
        curr_ids = torch.concat((curr_ids, turn_ids), dim=-1)
        drafter_out = drafter(
            curr_ids[:, -turn_ids.shape[-1] - 1 :],
            use_cache=True,
            past_key_values=drafter_cache,
        )
        # drafter_cache = drafter_out.past_key_values
        while curr_ids.shape[-1] < max_tokens:
            # =====================================================================
            # 1. Drafter generation
            # =====================================================================
            # Snapshot the drafter state before speculating so we can rewind on rejection
            drafted_tokens = [torch.argmax(drafter_out.logits[:, -1:, :], dim=-1)]
            next_drafter_token = drafted_tokens[-1]

            for _ in range(
                min(gamma - 1, max_tokens - curr_ids.shape[-1] - 1)
            ):  # gamma - 1 since we already have 1 draft candidate
                if next_drafter_token.item() == tokenizer.eos_token_id:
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

            n_drafted_tokens = len(drafted_tokens)
            draft_block = torch.cat(drafted_tokens, dim=-1) 

            # =====================================================================
            # 2. Get verification logits
            # =====================================================================
            # The verifier evaluates the current + drafted tokens
            verifier_out = verifier(
                (
                    # if first pass of turn, then pass turn prompt
                    torch.concat(
                        (curr_ids[:, -turn_ids.shape[-1] - 1 :], draft_block),
                        dim=-1,
                    )
                    if first
                    # otherwise, pass verifier token that still needs forward pass, and the drafted tokens
                    else torch.concat((curr_ids[:, -1:], draft_block), dim=-1)
                ),
                past_key_values=verifier_cache,
                use_cache=True,
            )
            first = False
            # verifier_cache = verifier_out.past_key_values

            # drafted tokens (length n_drafted + 1, because of bonus token at end)
            verifier_logits_slice = verifier_out.logits[:, -n_drafted_tokens - 1 :, :]
            verifier_tokens = torch.argmax(verifier_logits_slice, dim=-1)

            # =====================================================================
            # 3: Exact Greedy Verification & Metric Tagging
            # =====================================================================
            eq = draft_block == verifier_tokens[:, :-1]  # exclude bonus token
            n_accepted_tokens = n_drafted_tokens if eq.all() else eq.int().argmin()

            # only verifier generated token if last accepted draft token is not EOS
            # makes sure that we don't accept another token if we accept an EOS
            # this only matters if all drafted tokens are accepted (since EOS is always at end of draft sequence)
            # but written like this for simplicity
            if (
                n_accepted_tokens > 0
                and draft_block[0, n_accepted_tokens - 1] == tokenizer.eos_token_id
            ):  # if we end with accepting eos, don't add extra token
                accepted_tokens = draft_block[:, :n_accepted_tokens]
            else:
                accepted_tokens = torch.cat(
                    (
                        draft_block[:, :n_accepted_tokens],
                        verifier_tokens[:, n_accepted_tokens : n_accepted_tokens + 1],
                    ),
                    dim=-1,
                )

            # The verified tokens produced this round
            curr_ids = torch.cat([curr_ids, accepted_tokens], dim=-1)

            # =====================================================================
            # 4: Drafter State Realignment
            # =====================================================================
            # Because the drafter generated gamma tokens speculatively, if any token
            # was rejected, its internal state has drifted into an invalid path.
            # roll back cache by number of rejected tokens;

            n_rejected = n_drafted_tokens - n_accepted_tokens
            drafter_cache.crop(min(0, -n_rejected + 1))  # type: ignore
            verifier_cache.crop(min(0, -n_rejected))  # type: ignore

            end_of_turn = accepted_tokens[0, -1] == tokenizer.eos_token_id

            # if last token is eos, we're done
            if not end_of_turn and curr_ids.shape[-1] < max_tokens:
                # update drafter cache, and pass through the bonus token (+1) if accepted
                drafter_out = drafter(
                    curr_ids[:, -1 - (1 if n_rejected == 0 else 0) :],
                    past_key_values=drafter_cache,
                    use_cache=True,
                )

            # add metrics
            end_time = time.perf_counter()

            cycles_data.append(
                {
                    "round": len(cycles_data),
                    "turn": turn_num,
                    "wall_time": end_time - start_time,
                    "n_drafted_tokens": n_drafted_tokens,
                    "n_accepted_tokens": int(n_accepted_tokens),
                    "n_added_tokens": accepted_tokens.shape[-1],
                    "len_pre_round": curr_ids.shape[-1] - accepted_tokens.shape[-1],
                    "len_post_round": curr_ids.shape[-1],
                }
            )

            # if last token is eos, we're done
            if end_of_turn:
                break

            start_time = time.perf_counter()
    
    drafter_cache = None
    verifier_cache = None
    
    return curr_ids, cycles_data
