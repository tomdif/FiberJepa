"""Repeat the original CLEAR World evaluation under a new training seed.

Only the checkpoint and output directory change. The upstream runner,
planning code, index files, manifests and held-out episodes stay fixed.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import omni_v12_stream_world as original
from .omni_v12_cache import file_digest, save_json


class Registry:
    def __init__(self, root, seed):
        self.root = root
        self.output = root / "replicate" / f"s{seed}" / "stream_world"

    def __truediv__(self, k):
        return self.output if k == "stream_world" else self.root / k


def run(a):
    s = a.fit
    index = Registry(original.ROOT, s)
    weights = Path(f"models/multimodal/v12_repeats/fiber_v10_clear_excluded_s{s}.pt")
    split = weights.with_suffix(".train_split.json")
    receipt = original.ROOT / "replicate" / f"s{s}_model.txt"
    lines = [row.split() for row in receipt.read_text().splitlines()]
    assert len(lines) == 2
    for pair, source in zip(lines, (weights, split), strict=True):
        assert pair == [file_digest(source), str(source)]
    assert split.read_bytes() == original.SPLIT.read_bytes()
    assert file_digest(weights) != original.WEIGHT
    doc = dict(
        fit=s,
        code=file_digest(Path(__file__)),
        stream=file_digest(Path(original.__file__)),
        model=lines[0][0],
        episodes=lines[1][0],
        receipt=file_digest(receipt),
        seed=[0, 1, 42],
        criterion="Full 26,000-step repeat. Compare all 1,200 matched CLEAR Strict starts after checking original-policy equivalence on two development streams per domain. No model selection. Report per seed and aggregate across all independent training seeds available, with matched compute and outcomes.",
    )
    index.output.parent.mkdir(exist_ok=True, parents=True)
    record = index.output.parent / "protocol.json"
    if record.exists():
        assert original.read(record) == doc
    else:
        save_json(record, doc)
    if not a.smoke:
        for k in original.base.DOMAINS:
            r = original.read(index.output / "dev2" / "full" / k / "eval_0" / "score.json")
            assert len(r["checks"]) == 2 and all(v["issued"] == v["replay"] for v in r["checks"])
    with patch.multiple(original, ROOT=index, CHECKPOINT=weights, SPLIT=split, WEIGHT=lines[0][0]):
        original.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", choices=[42, 3072], type=int, required=True)
    p.add_argument("--seed", choices=[0, 1, 42], type=int, required=True)
    p.add_argument("--smoke", choices=[0, 2], type=int, default=0)
    p.add_argument("--task", choices=original.base.DOMAINS, required=True)
    p.set_defaults(
        kind="full",
        data=Path("/root/jepa-lab/data"),
        upstream=Path("scratch/v12_official/le-wm"),
        clear=Path("scratch/CLEAR-LeWM"),
    )
    run(p.parse_args())
