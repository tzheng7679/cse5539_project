from typing import Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from specdec.hybrid_cache import RecGemmaCache

type ModelStr = Literal["mamba", "recgemma", "transformer"]

DEFAULT_CHUNK_SIZE = 1024


def _pass_mamba(
    model: PreTrainedModel,
    token: torch.Tensor,
    cache: DynamicCache | RecGemmaCache,
):
    """separate mamba implementation, since it also wipes cache if
    > 1 tokens are passed

    Parameters
    ----------
    model : PreTrainedModel
        _description_
    token : torch.Tensor
        _description_
    cache : DynamicCache | RecGemmaCache
        _description_

    Returns
    -------
    _type_
        _description_

    Raises
    ------
    ValueError
        _description_
    """
    return model(token, cache=cache, logits_to_keep=1)


def _pass_chunked(
    model: PreTrainedModel,
    uncached_tokens: torch.Tensor,
    cache: DynamicCache | RecGemmaCache,
    logits_to_keep: int = 1,
):
    seq_len = uncached_tokens.shape[-1]
    if seq_len == 0:
        return None

    is_hybrid_cache = isinstance(cache, RecGemmaCache)
    att_cache = cache.att_cache if is_hybrid_cache else cache

    prefix_len = max(0, seq_len - logits_to_keep)

    for start in range(0, prefix_len, DEFAULT_CHUNK_SIZE):
        chunk = uncached_tokens[:, start : min(start + DEFAULT_CHUNK_SIZE, prefix_len)]

        cur_pos = cache.get_seq_length()
        cache_pos = torch.arange(cur_pos, cur_pos + chunk.shape[-1], device=chunk.device)
        model(
            chunk,
            logits_to_keep=1,
            use_cache=True,
            past_key_values=att_cache,
            cache_position=cache_pos,
        )

    # do separate chunk for logits to keep, in case on boundary
    # e.g., logits_to_keep = 5, n_uncached_tokens=2049
    # chunks are 2048, so last chunk only has 1 output logit
    # instead of the 5 that we need
    chunk = uncached_tokens[:, prefix_len:]
    cur_pos = cache.get_seq_length()
    cache_pos = torch.arange(cur_pos, cur_pos + chunk.shape[-1], device=chunk.device)
    return model(
        chunk,
        use_cache=True,
        past_key_values=att_cache,
        cache_position=cache_pos,
        logits_to_keep=logits_to_keep,
    )


def pass_uncached_tokens(
    model: PreTrainedModel,
    uncached_tokens: torch.Tensor,
    cache: DynamicCache | RecGemmaCache,
    model_type: ModelStr,
    logits_to_keep: int = 1,
) -> CausalLMOutputWithPast | None:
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

    if model_type == "mamba":
        if logits_to_keep != 1:
            raise ValueError("Getting > 1 logits at once not supported for Mamba")
        return _pass_mamba(model, uncached_tokens, cache)
    else:
        return _pass_chunked(model, uncached_tokens, cache, logits_to_keep)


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


def get_drafter_cache(
    drafter: PreTrainedModel,
    drafter_type: ModelStr,
    gamma: int | None = None,
) -> DynamicCache | RecGemmaCache:
    match drafter_type:
        case "transformer":
            drafter_cache = DynamicCache(config=drafter.config)
        case "recgemma":
            if not isinstance(gamma, int):
                raise TypeError("Gamma should be passed for non-transformers")
            drafter_cache = RecGemmaCache(drafter, gamma)
        case "mamba":
            if not isinstance(gamma, int):
                raise TypeError("Gamma should be passed for non-transformers")
            drafter_cache = DynamicCache(config=drafter.config)
            drafter_cache.activate_past_recording(recurrent_states_to_keep=gamma - 1)
        case _:
            raise ValueError("invalid drafter type")

    return drafter_cache


def draft_remaining_tokens(
    drafter: PreTrainedModel,
    drafter_type: ModelStr,
    prev_drafter_logits: torch.Tensor,
    drafter_tokens: torch.Tensor,
    drafter_cache: DynamicCache | RecGemmaCache,
    stop_token_id: int,
    remaining_draft_tokens: int,
) -> tuple[None | CausalLMOutputWithPast, int]:
    # get the first draft token from previous prefill/last round
    torch.argmax(prev_drafter_logits[-1, -1], out=drafter_tokens[0])
    n_drafted_tokens = 1
    drafter_out = None
    for prev_draft_token_idx in range(remaining_draft_tokens):
        prev_draft_token = drafter_tokens[None, prev_draft_token_idx : prev_draft_token_idx + 1]
        if prev_draft_token == stop_token_id:
            break

        if drafter_type == "recgemma":
            assert isinstance(drafter_cache, RecGemmaCache), "should be so if recgemma drafter"
            drafter_cache.save_rec_states()

        # get logits
        drafter_out = pass_uncached_tokens(
            model=drafter,
            uncached_tokens=prev_draft_token,
            cache=drafter_cache,
            model_type=drafter_type,
        )  # NOTE: this is greedy sampling
        assert drafter_out is not None and drafter_out.logits is not None, "Should be set"
        torch.argmax(
            drafter_out.logits[0, -1, :],
            dim=-1,
            out=drafter_tokens[prev_draft_token_idx + 1],
        )
        n_drafted_tokens += 1
    return drafter_out, n_drafted_tokens


def verify_tokens(
    verifier: PreTrainedModel,
    curr_ids: torch.Tensor,
    drafter_tokens: torch.Tensor,
    verifier_cache: DynamicCache | RecGemmaCache,
    n_drafted_tokens: int,
):
    verifier_in = torch.concat(
        (
            curr_ids[:, verifier_cache.get_seq_length() :],
            drafter_tokens[:n_drafted_tokens].unsqueeze(0),  # add dummy batch dimension to match curr_ids
        ),
        dim=-1,
    )
    verifier_out = pass_uncached_tokens(
        model=verifier,
        model_type="transformer",
        uncached_tokens=verifier_in,
        cache=verifier_cache,
        logits_to_keep=n_drafted_tokens + 1,
    )
    assert verifier_out is not None and verifier_out.logits is not None, "should be at least > 0 tokens passed"
    # verifier tokens (length n_drafted_tokens + 1, because of bonus token at end)
    assert verifier_out.logits.shape[1] == n_drafted_tokens + 1, "Should be this after passing logits_to_keep"
    verifier_tokens = torch.argmax(verifier_out.logits[0], dim=-1)
    return verifier_tokens


def match_tokens(
    n_curr_ids: int,
    drafter_tokens: torch.Tensor,
    verifier_tokens: torch.Tensor,
    n_drafted_tokens: int,
    stop_token_id: int,
    include_stop_token: bool,
    max_tokens: int,
) -> tuple[torch.Tensor, bool, int | torch.Tensor, int]:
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
    elif n_curr_ids + n_matching_tokens >= max_tokens:
        stop = True
        assert n_curr_ids + n_matching_tokens <= max_tokens, (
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
            stop = False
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
    return accepted_tokens, stop, n_matching_tokens, n_accepted_draft_tokens


def marshall_end_tokens(tokenizer, stop_token: str | int, eot_token: str | int | None) -> tuple[int, int | None]:
    """handle stop token marshalling. Checks that we can get a single int for stop_token_id and eot_token_id.

    Parameters
    ----------
    tokenizer : _type_
        _description_
    stop_token_str : _type_
        _description_
    stop_token_id : _type_
        _description_

    Returns
    -------
    _type_
        _description_

    Raises
    ------
    ValueError
        _description_
    """
    if isinstance(stop_token, str):
        stop_token_id = tokenizer.convert_tokens_to_ids(stop_token)
        assert isinstance(stop_token_id, int), "should be single int"
    elif isinstance(stop_token, int):
        stop_token_id = stop_token
    else:
        raise TypeError("stop_token should be passed, and as an int or str")

    if eot_token is None:
        eot_token_id = None
    elif isinstance(eot_token, str):
        eot_token_id = tokenizer.convert_tokens_to_ids(eot_token)
        assert isinstance(eot_token_id, int), "should be single int"
    elif isinstance(eot_token, int):
        eot_token_id = eot_token
    else:
        raise TypeError("eot_token should be passed, and as an int or str")
    # for tracking where the end of turns is; this is always used, even w/ gemma-1 which uses <eos><end_of_turn>
    return stop_token_id, eot_token_id
