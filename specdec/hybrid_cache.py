####################################################################################
# NOTE: we are using a static cache for our recurrent states, but a dynamic cache for the attention states
# This is a bit inconsistent, but it shouldn't make too much of a difference;
# results with the baselines are done with a dynamic cache, so I stick with that here for consistency
####################################################################################


from typing import Any

import torch
from transformers.cache_utils import DynamicCache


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
            if key not in self.saved_states[self.cache_pos]:  # i.e., if we haven't init'd the state for curr. pos.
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

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]: # type: ignore
        if layer_idx % 3 != 2 and len(self.layers) > 2:
            layer_idx = 2
        return super().get_mask_sizes(cache_position, layer_idx) # type: ignore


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

    def get_seq_length(self, layer_idx: int = 0):
        return self.att_cache.get_seq_length(layer_idx)
