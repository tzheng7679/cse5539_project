from pathlib import Path

from runners.qualitative.base import run

run(
    verifier_name="google/gemma-7b-it",
    drafter_name="google/recurrentgemma-2b-it",
    drafter_is_hybrid=True,
    out_path=Path("data/v_gemma1_d_recurrentgemma"),
    stop_str="<eos>",
    min_tokens=128,
    include_stop_token=True,
)
