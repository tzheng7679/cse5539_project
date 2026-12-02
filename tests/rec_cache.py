"""Basic test for if patch and recurrent cache work properly"""

import gc
import random

import torch
import transformers

from specdec.hybrid_cache import RecGemmaCache
from specdec.recurrentgemma_patch import patch_recurrent_gemma_stateful_prefill

test_str = "Write me a poem. Talk about cheese and LeBron James' 2015-16 season."
name = "google/recurrentgemma-2b-it"
device = "cuda"

bnb_config = transformers.BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)
tokenizer = transformers.AutoTokenizer.from_pretrained(name)
test_ids = tokenizer.encode(test_str, device=device, return_tensors="pt").to("cuda")


# Generate with prefill
def get_drafter():
    return transformers.AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb_config).to("cuda")  # type: ignore


with torch.inference_mode():
    drafter = get_drafter()
    ref_logits = drafter(test_ids, logits_to_keep=1).logits

    del drafter
    gc.collect()
    torch.cuda.empty_cache()


# Generated with patched forward
with torch.inference_mode():
    drafter = transformers.AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb_config).to("cuda")  # type: ignore
    patch_recurrent_gemma_stateful_prefill(drafter)
    cache = RecGemmaCache(drafter, gamma=5)

    for i in range(0, test_ids.shape[-1], 5):
        print("Drafting")
        for n_drafted_tokens in range(min(5, test_ids.shape[-1] - i)):
            chunk = test_ids[:, i + n_drafted_tokens : i + n_drafted_tokens + 1]
            pos = torch.tensor([i + n_drafted_tokens], device=device)
            if n_drafted_tokens > 0:
                cache.save_rec_states()
            out = drafter(
                chunk,
                past_key_values=cache.att_cache,
                cache_position=pos,
                use_cache=True,
                logits_to_keep=1,
            )
            print(chunk)
        rollback = random.randint(0, n_drafted_tokens - 1)
        cache.crop(-rollback)
        print("correcting:")
        print(rollback)
        if rollback > 0:
            chunk = test_ids[:, i + n_drafted_tokens - rollback + 1 : i + n_drafted_tokens + 1]
            print(chunk)
            pos = torch.arange(
                i + n_drafted_tokens - rollback + 1,
                i + n_drafted_tokens + 1,
                device=device,
            )
            out = drafter(
                chunk,
                past_key_values=cache.att_cache,
                cache_position=pos,
                use_cache=True,
                logits_to_keep=1,
            )

    patched_logits = out.logits[:, -1, :]  # type: ignore

print(patched_logits - ref_logits)
print((patched_logits - ref_logits).abs().max())
