import math

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache

from specdec.hybrid_cache import RecGemmaCache

CHUNK_SIZE = 1024


def pass_uncached_tokens(
    model: PreTrainedModel,
    uncached_tokens: torch.Tensor,
    cache: DynamicCache | RecGemmaCache,
    logits_to_keep: int = 1,
):
    """Caches tokens in model KV cache that have not been passed yet.

    This is primarily intended for the drafter model, if it needs to add verifier's bonus token or EOS token
    and prefill if we have a particularly long prompt

    Parameters
    ----------
    model : PreTrainedModel
    uncached_tokens : torch.Tensor
        The tensor of **uncached** tokens. So `curr_ids` or equivalent should be sliced before passing in
    att_cache : DynamicCache
        The attention block cache; (RecGemmaCache.att_cache, if hybrid)

    Returns
    -------
    _type_
        The output from the model after passing
    """ 

    is_hybrid_cache = isinstance(cache, RecGemmaCache)

    model_out = None
    for start in range(0, uncached_tokens.shape[-1], CHUNK_SIZE):
        chunk = uncached_tokens[:, start : start + CHUNK_SIZE]
        cur_pos = cache.get_seq_length()
        cache_pos = torch.arange(cur_pos, cur_pos + chunk.shape[-1], device=chunk.device)
        chunk_logits_to_keep = 1 if uncached_tokens.shape[-1] - start > CHUNK_SIZE else logits_to_keep
        model_out = model(
            chunk,
            use_cache=True,
            past_key_values=cache.att_cache if is_hybrid_cache else cache,
            cache_position=cache_pos,
            logits_to_keep=chunk_logits_to_keep,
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
