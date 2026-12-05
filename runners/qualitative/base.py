from pathlib import Path

import pandas as pd

from runners.shared import get_model, get_tokenizer
from specdec.qualitative import qualitative_speculative_generate_and_eval
from specdec.shared import ModelStr


def run(
    verifier_name: str,
    drafter_name: str,
    drafter_type: ModelStr,
    out_path: Path,
    stop_str: str,
    eot_str: str | None,
    include_stop_token: bool,
):
    assert drafter_type in ["transformer", "mamba", "hybrid"]
    dataset = pd.read_parquet("data/speed/qualitative")

    device = "cuda"
    tokenizer = get_tokenizer(verifier_name, device_map=device)
    verifier = get_model(verifier_name, False).to(device)  # type: ignore
    drafter = get_model(drafter_name, False).to(device)  # type: ignore

    for i in range(len(dataset)):
        problem = dataset.iloc[i]
        id = problem["question_id"]
        print(f"starting q{i}, id: {id}")

        cycles_file = out_path / (f"cycles/{id}.parquet")
        metadata_file = out_path / (f"metadata/{id}.parquet")
        cycles_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)

        if cycles_file.exists() or metadata_file.exists():
            print("data already exists, skipping")
        else:
            print(f"starting {i}, id:{id}")
            _token_ids, cycles_data, perf_data = qualitative_speculative_generate_and_eval(
                turns=problem["turns"],
                verifier=verifier,
                drafter=drafter,
                tokenizer=tokenizer,
                drafter_type=drafter_type,
                gamma=5,
                max_tokens=verifier.config.max_position_embeddings,
                stop_token=stop_str,
                eot_token=eot_str,
                include_stop_token=include_stop_token,
            )

            print(f"finished {i}, id:{id}, {_token_ids.shape}")

            cycles_df = pd.DataFrame(cycles_data)
            cycles_df["question_id"] = id
            cycles_df.to_parquet(cycles_file)

            perf_df = pd.DataFrame(perf_data)
            perf_df["question_id"] = id
            perf_df.to_parquet(metadata_file)
