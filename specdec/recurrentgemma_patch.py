import types

import torch
import torch.nn.functional as F


def patch_recurrent_gemma_stateful_prefill(model):
    """
    Patches HF RecurrentGemma (transformers v5.x) so multi-token forward passes
    (seq_len > 1) continue from existing conv1d_state and rg_lru.recurrent_states
    whenever position_ids[0, 0] > 0
    """

    for layer in model.model.layers:
        block = layer.temporal_block

        # --- Case A: Sliding-window attention layers (layers 2, 5, 8, ...) ---
        # skip, no patch needed
        if not hasattr(block, "rg_lru"):
            continue

        # --- Otherwise it's a recurrent block
        # Just need to path the forward call, since it overwrites states by default
        # for seq_len > 1
        orig_block_forward = block.forward

        def stateful_block_forward(
            self,
            input_states: torch.Tensor,
            position_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            use_cache: bool = True,
            _orig=orig_block_forward,
            **kwargs,
        ) -> tuple[torch.Tensor, None]:
            is_continuation = (
                use_cache
                and position_ids is not None
                and position_ids.shape[1] > 1
                and position_ids[0, 0].item() > 0
                and self.conv1d_state is not None
            )
            if not is_continuation:
                return _orig(
                    input_states,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    use_cache=use_cache,
                    **kwargs,
                )

            y_branch = self.act_fn(self.linear_y(input_states))
            x_branch = self.linear_x(input_states).transpose(1, 2)  # [B, D, L]

            # Prepend saved conv1d_state ([B, D, conv1d_width - 1]) instead of zero-padding
            conv_state_len = self.conv1d_width - 1
            x_padded = torch.cat([self.conv1d_state, x_branch], dim=-1)  # type: ignore
            self.conv1d_state = x_padded[:, :, -conv_state_len:]

            # Depthwise conv1d with padding=0 produces exact length L
            x_conv = F.conv1d(
                x_padded,
                self.conv_1d.weight,
                self.conv_1d.bias,
                groups=x_branch.shape[1],
            ).transpose(1, 2)  # [B, L, D]

            x_lru = self.rg_lru(x_conv, position_ids)
            hidden_states = self.linear_out(x_lru * y_branch)
            return hidden_states, None

        block.forward = types.MethodType(stateful_block_forward, block)
