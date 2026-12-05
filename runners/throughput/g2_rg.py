from pathlib import Path

from runners.throughput.base import run

run(
    verifier_name="google/gemma-2-9b-it",
    drafter_name="google/recurrentgemma-2b-it",
    drafter_type='recgemma',
    out_path=Path("data/v_gemma2_d_recurrentgemma"),
    stop_str="<end_of_turn>",
    min_tokens=128,
    include_stop_token=False,
)
