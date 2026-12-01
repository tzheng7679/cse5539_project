from pathlib import Path

import pandas as pd
import torch
import transformers

from specdec.qualitative import qualitative_speculative_generate_and_eval


def run(
    verifier_name: str,
    drafter_name: str,
    drafter_is_hybrid: bool,
    out_path: Path,
    stop_str: str,
    include_stop_token: bool,
):
    dataset = pd.read_parquet("data/speed/qualitative")
    tokenizer = transformers.AutoTokenizer.from_pretrained(verifier_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verifier = transformers.AutoModelForCausalLM.from_pretrained(
        verifier_name,
        config={
            "rope_type": "linear",
            "factor": 2.0,
        },
    ).to(device)  # type: ignore
    drafter = transformers.AutoModelForCausalLM.from_pretrained(drafter_name).to(device)  # type: ignore

    for i in range(len(dataset)):
        problem = dataset.iloc[i]

        id = problem["question_id"]
        cycles_file = out_path / (f"cycles/{id}.parquet")
        metadata_file = out_path / (f"metadata/{id}.parquet")
        cycles_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        if not cycles_file.exists() or not metadata_file.exists():
            token_ids, data, metadata = qualitative_speculative_generate_and_eval(
                problem["turns"],
                verifier,
                drafter,
                drafter_is_hybrid,
                tokenizer,
                gamma=5,
                max_tokens=verifier.config.max_position_embeddings,
                stop_token_id=tokenizer.convert_tokens_to_ids(stop_str),
                include_stop_token=include_stop_token,
            )

            cycles_df = pd.DataFrame(data)
            cycles_df["question_id"] = id
            cycles_df.to_parquet(cycles_file)

            metadata_df = pd.DataFrame(metadata)
            metadata_df["question_id"] = id
            metadata_df.to_parquet(metadata_file)
