from pathlib import Path

from runners.qualitative.base import run

run(
    verifier_name="allenai/open-instruct-pythia-6.9b-tulu",
    drafter_name="EleutherAI/pythia-410m",
    drafter_type="transformer",
    out_path=Path("data/v_pythia_d_pythia"),
    stop_str="<|endoftext|>",
    eot_str="<|endoftext|>",
    include_stop_token=False,
)
