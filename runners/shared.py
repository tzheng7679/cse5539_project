import torch
import transformers

from specdec.recurrentgemma_patch import patch_recurrent_gemma_stateful_prefill

DEFAULT_CONTEXT = 8192


def get_model(model_name: str, use_rope: bool, **kwargs):
    config = transformers.AutoConfig.from_pretrained(model_name)
    config.dtype = torch.bfloat16
    if use_rope:
        rope_theta = getattr(config, "rope_theta", None) or 10000.0
        config.rope_scaling = {
            "rope_type": "linear",
            "factor": 2.0,
            "rope_theta": rope_theta,
        }
        assert config.max_position_embeddings == DEFAULT_CONTEXT, "since it's that for Gemma 1/2"
        config.max_position_embeddings = DEFAULT_CONTEXT * 2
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
