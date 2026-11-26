from typing import Any

import torch
from transformers.cache_utils import DynamicCache

####################################################################################
# NOTE: we are using a static cache for our recurrent states, but a dynamic cache for the attention states
# This is a bit inconsistent, but it shouldn't make too much of a difference;
# results with the baselines are done with a dynamic cache, so I stick with that here for consistency
####################################################################################


class RecGemmaStateCache:
    """In-place GPU buffer for RecurrentGemma's recurrent states.

    This is a 'static' cache, where we always allocate space for 5 state entries.
    """

    saved_states: tuple[dict, ...]
    """`gamma - 1` - long list of stored recurrent states"""
    cache_pos: int
    """The position in `self.saved_states` to write to if `save`ing a new state.
    Equivalently, this is the current length of the cache (i.e., the number of live stored states)
    """
    model: Any

    def __init__(self, model, gamma: int):
        """Init cache for recurrent states over `gamma - 1` tokens.
        Only needs to store `gamma - 1` values as we don't need to the state from
        before passing the first verifier token, nor from after passing the last drafter token
        """
        self.model = model

        # initialize empty memory for the state
        self.saved_states = tuple([{} for _ in range(gamma - 1)])
        for key, parent_block, attribute in self._iter_recurrent_refs():
            state = getattr(parent_block, attribute)
            for i in range(gamma - 1):
                self.saved_states[i][key] = torch.empty_like(state)

        self.cache_pos = 0

    def _iter_recurrent_refs(self):
        """Returns an iterable over all of the recurrent states in the RecurrentGemma model, composed of three elements

        - a tuple of (`layer_idx`, name of state attribute)
        - The reference parent of the state attribute (i.e., the block containing the state, but not the state itself)
        - The name of the state attribute

        Where a state attribute is either `recurrent_states` or `conv1d_state`
        """
        for i, layer in enumerate(self.model.model.layers):
            # so this should yield a state for 2 of every 3 layers (2:1 rec. to attention ratio for recurrentgemma)
            tb = layer.temporal_block

            # check for RG-LRU states
            if hasattr(tb, "rg_lru") and getattr(tb.rg_lru, "recurrent_states", None) is not None:
                yield (i, "recurrent_states"), tb.rg_lru, "recurrent_states"
            # check for Conv1D states
            if getattr(tb, "conv1d_state", None) is not None:
                yield (i, "conv1d_state"), tb, "conv1d_state"

    def save(self):
        if self.cache_pos >= len(self.saved_states):
            raise IndexError(
                f"Cannot save another state; cache position = {self.cache_pos} for cache size = {len(self.saved_states)}"  # noqa: E501
            )
        for key, parent_block, attr in self._iter_recurrent_refs():
            t = getattr(parent_block, attr)
            if key not in self.saved_states[self.cache_pos]: # i.e., if we haven't init'd the state for curr. pos.
                self.saved_states[self.cache_pos][key] = torch.empty_like(t)
            # then this copies the state into the cache
            self.saved_states[self.cache_pos][key].copy_(t, non_blocking=True)

        self.cache_pos += 1

    def crop(self, tokens_to_remove: int):
        """Remove `-tokens_to_remove` tokens from the cache.
        
        Like with `crop` for `DynamicCache`, this takes the number of tokens to remove as a negative number
        """
        # no need to restore if not removing any tokens
        if tokens_to_remove >= 0:
            if tokens_to_remove > 0:
                raise IndexError(f"Cannot crop with positive tokens_to_remove = {tokens_to_remove}")
            self.cache_pos = 0
            return

        restore_idx = self.cache_pos + tokens_to_remove

        if restore_idx < 0:
            raise IndexError(
                f"Would crop to negative index {self.cache_pos} + ({tokens_to_remove}) - 1 = {restore_idx}"
            )

        for key, parent_block, rec_state in self._iter_recurrent_refs():
            getattr(parent_block, rec_state).copy_(self.saved_states[restore_idx][key], non_blocking=True)

        # then reset to empty cache
        self.cache_pos = 0


class RecGemmaAttentionCache(DynamicCache):
    """KV cache for attention layers of RecurrentGemma.
    Functions like `DynamicCache`, but only performs `crop` on attention layers
    (regular crop gives an error, because it tries to crop on recurrent layers,
    which is a very bad idea)."""

    def crop(self, tokens_to_remove: int):
        # only crop every 3rd layer, since those are the attentions
        for layer_idx in range(2, len(self.layers), 3):
            self.layers[layer_idx].crop(tokens_to_remove)  # type: ignore

    def get_seq_length(self, layer_idx: int = 0) -> int:
        # Overridden so that the cache is maintained from run to run; otherwise, this is invalid
        # Layer 0 is recurrent (always empty); layer 2 is the first attention layer
        if layer_idx == 0 and len(self.layers) > 2:
            layer_idx = 2
        return super().get_seq_length(layer_idx)


class RecGemmaCache:
    """Cache for both the attention and recurrent layers.
    
    This is meant to mimic a regular DynamicCache, so that the cache API used in the SD loop is as
    similar to a transformer-only model as possible.

    One thing that is different is that you have to call save_rec_states after every token generation
    """

    rec_cache: RecGemmaStateCache
    att_cache: RecGemmaAttentionCache

    def __init__(self, model, gamma: int):
        model.model._setup_cache(
            model.config,
            batch=1,
            device=model.device,
            dtype=model.dtype,
        )
        self.rec_cache = RecGemmaStateCache(model, gamma)
        self.att_cache = RecGemmaAttentionCache(config=model.config)
        self.att_cache.activate_past_recording()

    def crop(self, tokens_to_remove: int):
        self.att_cache.crop(tokens_to_remove)
        self.rec_cache.crop(tokens_to_remove)

    def save_rec_states(self):
        self.rec_cache.save()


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
    """Data for qualitative split. This does not include high-quality turn-to-turn timings
    but does include some memory measurements and acceptance stats.

    Parameters
    ----------
    turns : list[str]
        The prompts of each turn to pass to the model
    verifier
    drafter
        The RecurrentGemma hybrid drafter; this MUST be recurrentgemma, or else all of
        the caching stuff in this method does not make sense whatsoever.
    tokenizer
    gamma : int
        The maximum number of drafted tokens at each cycle. Usually, will draft `gamma`
        tokens, but may be less so that we don't go over `max_tokens`
    max_tokens : int
        The max tokens to put in the sequence
    device : str, optional
        Device str, by default "cuda"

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

    drafter_cache = RecGemmaCache(drafter, gamma)

    verifier_cache = DynamicCache()
    verifier_cache.activate_past_recording()
    curr_ids = torch.empty((1, 0), device=device, dtype=torch.long)

    for turn_num, turn in enumerate(turns):
        # ====================================================================
        # PRE-TURN SETUP
        # ====================================================================
        # reset peak memory stats before recording them
        torch.cuda.reset_peak_memory_stats()
        beginning_max_mem = torch.cuda.max_memory_allocated()
        # this one might not be set if we're at the max tokens bound
        verifier_prefill_max_mem = None
        drafter_prefill_max_mem: int
        generation_max_mem : int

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
        # if a chat model; all models I benchmark should have a template,
        # but I'm testing locally with gpt2, which does not have a template.
        # So add this check
        if HAS_TEMPLATE:
            curr_str = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            template_and_prompt_ids = tokenizer.encode(
                curr_str[prev_str_len:], add_special_tokens=False, return_tensors="pt"
            ).to(device)
        else:
            template_and_prompt_ids = tokenizer.encode(turn, add_special_tokens=False, return_tensors="pt").to(device)

        curr_ids = torch.concat((curr_ids, template_and_prompt_ids), dim=-1)
        pre_content_ids_len = curr_ids.shape[-1]

        # ==================================================================
        # START OF TURN DRAFTER PREFILL
        # ==================================================================
        # if turn 0, we can just regular prefill; if not first turn, then we need to go token by token to prefill for
        # the turn, since the state and cache will always be overridden if you pass > 1 token
        prefill_start_idx = max(pre_template_and_prompt_len - 1, 0)
        if turn_num == 0:
            drafter_out = drafter(
                # get the last previously generated token, plus whatever tokens we just added
                curr_ids[:, prefill_start_idx:],
                use_cache=True,
                past_key_values=drafter_cache.att_cache,
            )
        else:
            drafter_out = None
            for idx in range(prefill_start_idx, curr_ids.shape[-1]):
                drafter_out = drafter(
                    # get the last previously generated token, plus whatever tokens we just added
                    curr_ids[:, idx : idx + 1],
                    use_cache=True,
                    past_key_values=drafter_cache.att_cache,
                )
            if drafter_out is None:
                raise ValueError(f"Did not pass in any tokens during turn {turn_num} prefill")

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

                drafter_cache.save_rec_states()
                drafter_out = drafter(
                    next_drafter_token,
                    past_key_values=drafter_cache.att_cache,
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
                # NOTE: this memory includes that from the prompt prefill, AND the first drafter pass.
                # This isn't very significant, but keep in mind if looking at granular memory usage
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
            eq = draft_block == verifier_tokens[:, :-1]  # exclude verifier-only token at end
            n_matching_tokens = n_drafted_tokens if eq.all() else eq.int().argmin()

            # only add verifier correction/bonus token if
            # - last accepted draft token is not EOS
            # - we have the room for it
            # makes sure that we don't accept another token if we accept an EOS
            # this only matters if all drafted tokens are accepted (since EOS is always at end of draft sequence)
            # but written like this for simplicity

            # don't add eos/eot to end of tokens;
            if n_matching_tokens > 0 and draft_block[0, n_matching_tokens - 1] == STOP_TOKEN_ID:
                stop = True
                accepted_tokens = draft_block[:, : n_matching_tokens - 1]
                # same as n_matching_tokens UNLESS we accepted an EOS token; then it is `n_matching_tokens - 1`
                n_accepted_draft_tokens = accepted_tokens.shape[-1]
            # check that we should add the verifier token
            elif curr_ids.shape[-1] + n_matching_tokens >= max_tokens:
                # we can just slice to end of n_matching_tokens
                # we will never have enough matching to go past limit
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
                            verifier_tokens[:, n_matching_tokens : n_matching_tokens + 1],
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
                # do bonus token separately: gemma's configured to reset its entire state if you pass more than 1 token
                if n_rejected == 0:
                    drafter_out = drafter(
                        curr_ids[:, -2:-1],
                        past_key_values=drafter_cache.att_cache,
                        use_cache=True,
                    )
                drafter_out = drafter(
                    curr_ids[:, -1:],
                    past_key_values=drafter_cache.att_cache,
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

        # record how long string is now, so we can subtract this from the templated string on the next turn,
        # and see what tokens we need to prefill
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
                "verifier_prefill_max_memory_usage": verifier_prefill_max_mem,
                "generation_max_memory_usage": generation_max_mem,
                "turn_wall_time": turn_wall_time,
            }
        )

    # clear memory from caches
    drafter_cache = None
    verifier_cache = None

    return curr_ids, cycles_data, metadata
