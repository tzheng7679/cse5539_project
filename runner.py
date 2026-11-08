from pathlib import Path

import pandas as pd
import transformers

from specdec import transformer_speculative_generate_and_eval

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = pd.read_parquet("data/speed/qualitative")
verifier = transformers.AutoModelForCausalLM.from_pretrained("google/gemma-7b-it").to(device)
drafter = transformers.AutoModelForCausalLM.from_pretrained("google/gemma-2b-it").to(device)
tokenizer = transformers.AutoTokenizer.from_pretrained("google/gemma-2b-it")

for i in range(len(dataset)):
    prob = dataset.iloc[i]

    id = prob['question_id']
    file = Path(f'data/gemma_gemma_results/{id}.parquet')
    if not file.exists():
        token_ids, data = transformer_speculative_generate_and_eval(prob['turns'], verifier, drafter, tokenizer, max_tokens=8192)
        df = pd.DataFrame(data)
        df['question_id'] = id
        df.to_parquet(file)
