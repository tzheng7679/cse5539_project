import os
from pathlib import Path

import pandas as pd
import transformers

from specdec import transformer_speculative_generate_and_eval

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

verifier_name = "openai-community/gpt2-medium"
verifier = transformers.AutoModelForCausalLM.from_pretrained(verifier_name).to(device)  # type: ignore

drafter_name  = "openai-community/gpt2"
drafter = transformers.AutoModelForCausalLM.from_pretrained(drafter_name).to(device)  # type: ignore

tokenizer = transformers.AutoTokenizer.from_pretrained(verifier_name)

dataset = pd.read_parquet("data/speed/qualitative")
# verifier = transformers.AutoModelForCausalLM.from_pretrained("google/gemma-7b-it")
# drafter = transformers.AutoModelForCausalLM.from_pretrained("google/gemma-2b-it")
# tokenizer = transformers.AutoTokenizer.from_pretrained("google/gemma-2b-it")

import gc
def report_gpu_memory(tag=""):
    # Force Python garbage collection to clean up unreferenced cycles first
    gc.collect() 
    
    # Check tensor allocation vs cached pool
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    print(f"[{tag}] Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")

for i in range(30):
    report_gpu_memory()
    prob = dataset.iloc[i]

    id = prob['question_id']
    file = Path(f'test/{id}.parquet')
    if not file.exists():
        token_ids, data = transformer_speculative_generate_and_eval(prob['turns'], verifier, drafter, tokenizer, max_tokens=1024)
        df = pd.DataFrame(data)
        df['question_id'] = id
        df.to_parquet(file)
