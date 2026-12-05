import gc
import json
from pathlib import Path

import pandas as pd
import torch

from runners.shared import get_model, get_tokenizer, use_rope
from specdec.shared import ModelStr
from specdec.throughput import throughput_speculative_generate_and_eval

N_SAMPLES = 90


def warmup(model, tokenizer):
    for i in range(5):
        model(
            **tokenizer(
                "This is a test prompt to warm up the GPU; does it help? IDK but it's better than nothing",
                return_tensors="pt",
            ).to(model.device)
        )


def run(
    verifier_name: str,
    drafter_name: str,
    drafter_type: ModelStr,
    out_path: Path,
    stop_str: str,
    include_stop_token: bool,
    min_tokens: int,
):
    print("running throughput run")
    device = "cuda"
    tokenizer = get_tokenizer(verifier_name, device_map=device)

    # stream to json file in case something breaks
    timings = []
    data_path = out_path / "throughput.jsonl"
    try:
        existing_data = pd.read_json(data_path, lines=True)
    except Exception:  # noqa: BLE001
        existing_data = None

    with open(data_path, "a") as json_file:
        prev_len_verifier_use_rope, rope_factor = use_rope(verifier_name, 0)
        verifier = get_model(verifier_name, prev_len_verifier_use_rope, rope_factor, device_map=device)
        prev_len_drafter_use_rope, rope_factor = use_rope(drafter_name, 0)
        drafter = get_model(drafter_name, prev_len_drafter_use_rope, rope_factor, device_map=device)
        warmup(verifier, tokenizer)
        warmup(drafter, tokenizer)

        for length_k in [1, 2, 8, 16]:
            length = length_k * 2**10
            verifier_use_rope, verifier_rope_factor = use_rope(verifier_name, length)
            if verifier_use_rope ^ prev_len_verifier_use_rope:
                del verifier
                gc.collect()
                torch.cuda.empty_cache()
                verifier = get_model(verifier_name, verifier_use_rope, verifier_rope_factor, device_map=device)
            prev_len_verifier_use_rope = verifier_use_rope

            # only use rope for transformers; recurrentgemma and mamba don't need it
            if drafter_type == "transformer":
                drafter_use_rope, drafter_rope_factor = use_rope(drafter_name, length)
                if drafter_use_rope ^ prev_len_drafter_use_rope:
                    del drafter
                    gc.collect()
                    torch.cuda.empty_cache()
                    drafter = get_model(drafter_name, drafter_use_rope, drafter_rope_factor, device_map=device)
                prev_len_drafter_use_rope = drafter_use_rope
            else:
                drafter_use_rope = False
                drafter_rope_factor = None

            warmup(drafter, tokenizer)
            warmup(verifier, tokenizer)


            dataset = pd.read_parquet(f"data/speed/throughput_{length_k}k").groupby("category")
            dataset = dataset.sample(N_SAMPLES // dataset.ngroups, random_state=length_k)
            # NOTE: fine for speed-bench, since each ISL
            # always 3 groups, and always 90 samples, which divides evenly
            # and always same number of questions per entropy level
            assert len(dataset) == N_SAMPLES, "should have number of samples"

            for i in range(len(dataset)):
                problem = dataset.iloc[i]
                id = problem["question_id"]
                print(f"Starting Q{i}, id: {id}")

                if existing_data is None or not existing_data["question_id"].isin([id]).any():
                    assert len(problem["turns"]) == 1, "throughput run is only single turn"
                    _token_ids, data = throughput_speculative_generate_and_eval(
                        prompt_str=problem["turns"][0],
                        verifier=verifier,
                        drafter=drafter,
                        drafter_type=drafter_type,
                        tokenizer=tokenizer,
                        gamma=5,
                        min_tokens=min_tokens,
                        max_tokens=verifier.config.max_position_embeddings,
                        stop_token=stop_str,
                        include_stop_token=include_stop_token,
                    )
                    print(f"Finished running Q{i}, id: {id}")
                    data["question_id"] = id
                    data["token_split"] = length_k
                    data["rope"] = drafter_use_rope | verifier_use_rope
                    data["d_rope_factor"] = drafter_rope_factor
                    data["v_rope_factor"] = verifier_rope_factor
                    json_file.write(json.dumps(data) + "\n")
                    json_file.flush()
                    timings.append(data)
                else:
                    print("Skipping")

        timings_df = pd.DataFrame(timings)
        timings_df.to_parquet(out_path / "throughput.parquet")
