"""Larger local language model comparison using the same constrained timing tool."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fiberjepa.steering import Edit

from .modifier_agent import OPTIONS, prompt, tool
from .modifier_phrases import phrases

MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"


def score(lines, directory=None):
    import importlib.metadata

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    path = directory or snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    with (Path(path) / "model.safetensors").open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
        ):
            raise ValueError("Unexpected language model weights")
    model, tok = load(path, trust_remote_code=False)
    ids = [tok.encode(x, add_special_tokens=False) for x in OPTIONS]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(OPTIONS):
        raise ValueError("Expected single-token choices")
    options = mx.array([x[0] for x in ids])
    rows = []
    for text in lines:
        inputs = tok.encode(prompt(tok, text), add_special_tokens=False)
        logits = model(mx.array([inputs]))[0, -1].astype(mx.float32)
        rows.append(np.asarray(logits[options]))
    values = np.stack(rows)
    if not np.isfinite(values).all():
        raise ArithmeticError("Invalid language logits")
    edits = [tool(OPTIONS[i]) for i in values.argmax(-1)]
    return dict(
        model=MODEL,
        revision=REVISION,
        device="Apple GPU",
        versions={k: importlib.metadata.version(k) for k in ("mlx", "mlx-lm", "transformers")},
        scores=values.tolist(),
        edits=edits,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "test", "request"))
    cli.add_argument("--request")
    cli.add_argument("--directory", type=Path)
    args = cli.parse_args()
    if args.split == "request":
        print(json.dumps(score([args.request], args.directory)["edits"][0]))
    else:
        if (
            args.split == "test"
            and not Path("benchmarks/multimodal/frozen/modifiers.json").is_file()
        ):
            raise ValueError("Freeze the agent before scoring")
        rows = phrases()[args.split]
        doc = score([t for t, _ in rows], args.directory)
        output = Path("results/multimodal/modifiers") / args.split / "mlx.json"
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(json.dumps(doc, indent=2) + "\n")
        choices = [Edit.from_dict(o).code for o in doc["edits"]]
        print(sum(x == y for x, (_, y) in zip(choices, rows, strict=True)), "of", len(rows))
