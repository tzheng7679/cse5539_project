from pathlib import Path

from runners.throughput.base import run

run(
    verifier_name="google/gemma-3-270m-it",
    drafter_name="google/gemma-3-270m-it",
    drafter_is_hybrid=False,
    out_path=Path("data/v_gemma1_d_gemma1"),
    stop_str="<end_of_turn>",
    min_tokens=128,
    include_stop_token=False,
)
