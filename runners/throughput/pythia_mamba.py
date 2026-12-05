from pathlib import Path

from runners.throughput.base import run

run(
    verifier_name="allenai/open-instruct-pythia-6.9b-tulu",
    drafter_name="state-spaces/mamba-130m-hf",
    drafter_type="recgemma",
    out_path=Path("data/v_pythia_d_mamba"),
    stop_str="<|endoftext|>",
    include_stop_token=False,
    min_tokens=128,
)
