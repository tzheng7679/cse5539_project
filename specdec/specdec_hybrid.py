import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache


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


