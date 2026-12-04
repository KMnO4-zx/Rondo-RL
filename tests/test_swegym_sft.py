import runpy
from pathlib import Path

import numpy as np


def test_sft_supervises_recorded_reasoning_and_skips_empty_thinking_block(tokenizer):
    script = Path(__file__).resolve().parents[1] / "scripts" / "swegym_sft.py"
    build_datum = runpy.run_path(str(script))["build_datum"]
    row = {"tools": [], "messages": [
        {"role": "user", "content": "Read the file."},
        {"role": "assistant", "content": "Opening the file."},
        {"role": "tool", "content": "hello"},
        {"role": "assistant", "reasoning_content": "The file contains a greeting.", "content": "Done."},
    ]}
    datum = build_datum(row, tokenizer)
    targets = datum.loss_fn_inputs["target_tokens"].tolist()
    weights = datum.loss_fn_inputs["weights"].to_numpy()
    spans = np.flatnonzero(np.diff(weights, prepend=0, append=0)).reshape(-1, 2)
    assert [tokenizer.decode(targets[start:end]) for start, end in spans] == [
        "Opening the file.<|im_end|>",
        "The file contains a greeting.\n</think>\n\nDone.<|im_end|>",
    ]
