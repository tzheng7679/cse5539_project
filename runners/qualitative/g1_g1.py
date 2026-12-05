from pathlib import Path

from runners.qualitative.base import run

run(
    verifier_name="google/gemma-7b-it",
    drafter_name="google/gemma-2b-it",
    drafter_type='transformer',
    out_path=Path("data/v_gemma1_d_gemma1"),
    stop_str="<eos>",
    eot_str="<end_of_turn>",
    include_stop_token=True,
)
