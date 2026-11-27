from pathlib import Path

import pandas as pd
import torch
import transformers

from specdec_transformer import qualitative_transformer_speculative_generate_and_eval

# verifier_name = "openai-community/gpt2-medium"
# drafter_name = "openai-community/gpt2"
verifier_name = "google/gemma-2-9b-it"
drafter_name = "google/gemma-2-2b-it"
out_path = Path("data/v_gemma2_d_gemma2/")
# verifier_name = "google/gemma-7b-it"
# drafter_name = "google/gemma-2b-it"
# out_path = Path('data/gemma_gemma_results/')

dataset = pd.read_parquet("data/speed/qualitative")
tokenizer = transformers.AutoTokenizer.from_pretrained(verifier_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
verifier = transformers.AutoModelForCausalLM.from_pretrained(verifier_name).to(device)  # type: ignore
drafter = transformers.AutoModelForCausalLM.from_pretrained(drafter_name).to(device)  # type: ignore

for i in range(len(dataset)):
    problem = dataset.iloc[i]

    id = problem["question_id"]
    cycles_file = out_path / (f"cycles/{id}.parquet")
    metadata_file = out_path / (f"metadata/{id}.parquet")
    cycles_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    if not cycles_file.exists() or not metadata_file.exists():
        token_ids, data, metadata = (
            qualitative_transformer_speculative_generate_and_eval(
                problem["turns"],
                verifier,
                drafter,
                tokenizer,
                gamma=5,
                stop_token_id=tokenizer.convert_tokens_to_ids("<end_of_turn>"),
                max_tokens=verifier.config.max_position_embeddings,
            )
        )

        cycles_df = pd.DataFrame(data)
        cycles_df["question_id"] = id
        cycles_df.to_parquet(cycles_file)

        metadata_df = pd.DataFrame(metadata)
        metadata_df["question_id"] = id
        metadata_df.to_parquet(metadata_file)
