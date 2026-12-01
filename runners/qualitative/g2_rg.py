from pathlib import Path

from runners.qualitative.base import run

run(
    verifier_name="google/gemma-2-9b-it",
    drafter_name="google/recurrentgemma-2b-it",
    drafter_is_hybrid=True,
    out_path=Path("data/v_gemma2_d_recurrentgemma"),
    stop_str="<end_of_turn>",
    include_stop_token=False,
)
