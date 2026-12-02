import json
from pathlib import Path

import pandas as pd
import torch
import transformers

from specdec.recurrentgemma_patch import patch_recurrent_gemma_stateful_prefill
from specdec.throughput import throughput_speculative_generate_and_eval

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


def run(
    verifier_name: str,
    drafter_name: str,
    drafter_is_hybrid: bool,
    out_path: Path,
    stop_str: str,
    include_stop_token: bool,
    min_tokens: int,
):
    tokenizer = transformers.AutoTokenizer.from_pretrained(verifier_name)

    # stream to json file in case something breaks
    data_path = out_path / "throughput.jsonl"
    try:
        existing_data = pd.read_json(data_path)
    except Exception:  # noqa: BLE001
        existing_data = None

    with open(data_path, "a") as json_file:
        timings = []
        for length in [1, 2, 8, 16]:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            use_rope = length * 1024 > DEFAULT_CONTEXT
            verifier = get_model(verifier_name, use_rope).to(device)  # type: ignore
            drafter = get_model(drafter_name, use_rope and not drafter_is_hybrid).to(device)  # type: ignore

            dataset = pd.read_parquet(f"data/speed/throughput_{length}k")
            for i in range(len(dataset)):
                problem = dataset.iloc[i]
                id = problem["question_id"]

                print(existing_data)
                if existing_data is None or not existing_data["question_id"].isin([id]).any():
                    assert len(problem["turns"]) == 1, "throughput run is only single turn"
                    _token_ids, data = throughput_speculative_generate_and_eval(
                        problem["turns"][0],
                        verifier,
                        drafter,
                        drafter_is_hybrid,
                        tokenizer,
                        gamma=5,
                        max_tokens=DEFAULT_CONTEXT if not use_rope else DEFAULT_CONTEXT * 2,
                        stop_token_id=tokenizer.convert_tokens_to_ids(stop_str),
                        include_stop_token=include_stop_token,
                        min_tokens=min_tokens,
                    )
                    data["question_id"] = id
                    data["token_split"] = length
                    data["rope"] = use_rope
                    json_file.write(json.dumps(data) + "\n")
                    json_file.flush()
                    timings.append(data)

                print(i)
        timings_df = pd.DataFrame(timings)
        timings_df.to_parquet(out_path / "throughput.parquet")
