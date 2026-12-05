import torch
import transformers

from specdec.recurrentgemma_patch import patch_recurrent_gemma_stateful_prefill


def use_rope(model_name: str, target_len: int):
    config = transformers.AutoConfig.from_pretrained(model_name)
    config.dtype = torch.bfloat16
    if hasattr(config, "max_position_embeddings") and target_len > config.max_position_embeddings:
        assert isinstance(config.max_position_embeddings, int), "true after if"
        return True, target_len / config.max_position_embeddings
    return False, None


def get_model(model_name: str, use_rope: bool, rope_factor: float | None, **kwargs):
    config = transformers.AutoConfig.from_pretrained(model_name)
    config.dtype = torch.bfloat16

    if use_rope:
        assert hasattr(config, "max_position_embeddings") and isinstance(config.max_position_embeddings, int), (
            "should exist on config"
        )
        assert rope_factor is not None, "should be set if using rope"
        old_max_embeddings = config.max_position_embeddings
        rope_theta = getattr(config, "rope_theta", None) or 10000.0

        config.rope_scaling = {
            "rope_type": "linear",
            "factor": rope_factor,
            "rope_theta": rope_theta,
        }
        config.max_position_embeddings = int(old_max_embeddings * rope_factor)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, config=config, **kwargs)
    if "recurrentgemma" in model_name:
        patch_recurrent_gemma_stateful_prefill(model)
    return model


def get_tokenizer(verifier_name: str, **kwargs) -> transformers.PreTrainedTokenizer:
    """ALWAYS call this with the verifier model's name (since that's the tokens that we should be referencing)

    Parameters
    ----------
    verifier_name : str
    kwargs
        Intended for `device_map` specifically, but can be any other kwargs needed for `AutoTokenizer.from_pretrained`
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(verifier_name, **kwargs)
    # because it doesn't have this added by default
    # so add so that apply_chat_template works
    if verifier_name == "allenai/open-instruct-pythia-6.9b-tulu":
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}"
            "{{ '<|user|>\n' + message['content'] + '\n' }}"
            "{% elif message['role'] == 'assistant' %}"
            "{{ '<|assistant|>\n' + message['content'] + eos_token + '\n' }}"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}"
            "{{ '<|assistant|>\n' }}"
            "{% endif %}"
        )

    return tokenizer
