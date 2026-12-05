from pathlib import Path

from runners.throughput.base import run

run(
    verifier_name="allenai/open-instruct-pythia-6.9b-tulu",
    drafter_name="EleutherAI/pythia-410m",
    drafter_type="transformer",
    out_path=Path("data/v_pythia_d_pythia"),
    stop_str="<|endoftext|>",
    include_stop_token=False,
    min_tokens=128,
)
