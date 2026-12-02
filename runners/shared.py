import transformers

from specdec.recurrentgemma_patch import patch_recurrent_gemma_stateful_prefill

DEFAULT_CONTEXT = 8192


def get_model(model_name: str, use_rope: bool):
    config = transformers.AutoConfig.from_pretrained(model_name)
    if use_rope:
        rope_theta = getattr(config, "rope_theta", None) or 10000.0
        config.rope_scaling = {
            "rope_type": "linear",
            "factor": 2.0,
            "rope_theta": rope_theta,
        }
        assert config.max_position_embeddings == DEFAULT_CONTEXT, "since it's that for Gemma 1/2"
        config.max_position_embeddings = DEFAULT_CONTEXT * 2
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, config=config)
    if "recurrentgemma" in model_name:
        patch_recurrent_gemma_stateful_prefill(model)
    return model
