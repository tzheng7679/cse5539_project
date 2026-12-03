import torch
from transformers.cache_utils import DynamicCache


class MambaCache:
    """Pre-allocated static snapshot buffer for MambaCache (gamma - 1 slots)."""

    def __init__(self, model, gamma: int):
        self.cache = DynamicCache(
            model.config,
        )
        self.saved_states = tuple({} for _ in range(gamma - 1))
        for key, parent, attr in self._iter_state_refs():
            tensor = getattr(parent, attr)
            for i in range(gamma - 1):
                self.saved_states[i][key] = torch.empty_like(tensor)
        self.cache_pos = 0

    def _iter_state_refs(self):
        for i, layer in enumerate(self.cache.layers):
            for attr in ("conv_states", "recurrent_states", "ssm_states"):
                if getattr(layer, attr, None) is not None:
                    yield (i, attr), layer, attr

    def save_rec_states(self):
        for key, parent, attr in self._iter_state_refs():
            t = getattr(parent, attr)
            if key not in self.saved_states[self.cache_pos]:
                self.saved_states[self.cache_pos][key] = torch.empty_like(t)
            self.saved_states[self.cache_pos][key].copy_(t, non_blocking=True)
        self.cache_pos += 1

    def get_seq_length(self):
        return self.cache.get_seq_length()

    def crop(self, tokens_to_remove: int):
        if tokens_to_remove >= 0:
            if tokens_to_remove > 0:
                raise IndexError(f"Cannot crop with positive tokens_to_remove={tokens_to_remove}")
            self.cache_pos = 0
            return

        restore_idx = self.cache_pos + tokens_to_remove
        if restore_idx < 0:
            raise IndexError(f"Invalid restore_idx={restore_idx}")

        for key, parent, attr in self._iter_state_refs():
            getattr(parent, attr).copy_(self.saved_states[restore_idx][key], non_blocking=True)
        self.cache_pos = 0
