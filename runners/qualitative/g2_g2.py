from pathlib import Path

from runners.qualitative.base import run

run(
    verifier_name="google/gemma-2-9b-it",
    drafter_name="google/gemma-2-2b-it",
    drafter_type='transformer',
    out_path=Path("data/v_gemma2_d_gemma2"),
    stop_str="<end_of_turn>",
    eot_str=None,
    include_stop_token=False,
)
