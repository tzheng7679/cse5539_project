import torch
import gc
import transformers

device = 'cuda'
mamba_name = 'state-spaces/mamba-130m-hf'

mamba = transformers.AutoModelForCausalLM.from_pretrained(mamba_name).to(device)
torch.cuda.empty_cache()
gc.collect()
print(torch.cuda.memory_allocated())
mamba = transformers.AutoModelForCausalLM.from_pretrained(mamba_name).to(device)
torch.cuda.empty_cache()
gc.collect()
print(torch.cuda.memory_allocated())
mamba = transformers.AutoModelForCausalLM.from_pretrained(mamba_name).to(device)
torch.cuda.empty_cache()
gc.collect()
print(torch.cuda.memory_allocated())
mamba = transformers.AutoModelForCausalLM.from_pretrained(mamba_name).to(device)
torch.cuda.empty_cache()
gc.collect()
print(torch.cuda.memory_allocated())
mamba = transformers.AutoModelForCausalLM.from_pretrained(mamba_name).to(device)
torch.cuda.empty_cache()
gc.collect()
print(torch.cuda.memory_allocated())
