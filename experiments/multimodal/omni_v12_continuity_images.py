"""Only RGB thumbnails at/before decision for an independent view-continuity check."""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_sequence_eval as seq
from . import omni_v12_triview_eval as ref
from .omni_v12_cache import file_digest, save_json

OUT = ref.OUT.parent / "continuity_images"


def collect(name, x, ids, parent, plan):
    path = OUT / (name + ".json")
    expected = file_digest(parent)
    if path.exists():
        r = ref.read(path)
        assert r["input"] == expected and r["plan"] == plan
        return
    # Context stop is the fourth observed movement. All tested movements start at or after that.
    frames = np.stack([ref.method.resize(r[:5]) for r in x])
    assert frames.shape == (len(ids), 5, 112, 112, 3) and frames.dtype == np.uint8
    z = frames.reshape(len(ids), 5, 7, 16, 7, 16, 3).sum((3, 5), dtype=np.uint16)
    assert z.shape == (len(ids), 5, 7, 7, 3)
    # 16x16 cells have exact [0,65280] range before division.
    assert np.array_equal(z.sum((2, 3)), frames.sum((2, 3)))
    save_json(
        path,
        dict(
            name=name,
            plan=plan,
            input=expected,
            ids=ids,
            sums=z.tolist(),
            starts=[seq.f.sha(r) for r in frames],
        ),
    )
    print(name, len(z), flush=True)


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sets = seq.files()
    extra = ref.sources()
    one = seq.OUT / "plan.json"
    two = ref.OUT / "plan.json"
    assert ref.read(two)["registry"] == extra
    assert (
        file_digest(Path(seq.__file__)) == ref.read(one)["code"]
        and file_digest(Path(ref.__file__)) == ref.read(two)["code"]
    )
    plan = dict(
        code=file_digest(Path(__file__)),
        groups=list(sets),
        extra=list(extra),
        versions=[file_digest(q) for q in (one, two)],
        resize=file_digest(Path(ref.method.__file__)),
        rule="Compare the third to fourth image interval with the largest of the three earlier intervals. Use median absolute block RGB difference after 7x7 area averaging. Switch only if it exceeds 12 gray levels and four times the recent maximum. At a change of view use frames 0 to 3 from the alternate camera and frame 4 from the active camera. No check for exact equality across cameras, no future frames, labels or source IDs. Keep the original Joint predictor on all other inputs. Compare switched performance with a missing-history predictor trained on all nine sources. No thresholds chosen per source.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert ref.read(path) == plan
    else:
        save_json(path, plan)
    lk = file_digest(path)
    for name, meta in extra.items():
        target = "extra_" + name
        raw = ref.OUT / (name + ".json")
        x, u = ref.get(name, meta)
        rows = ref.read(raw)["rows"]
        assert [r["raw"] for r in rows] == u[:, 3:6].tolist()
        assert [r["img"] for r in rows] == [seq.f.sha(ref.method.resize(r)) for r in x]
        collect(target, x, meta["ids"], raw, lk)
    for name, info in sets.items():
        x, u, ids, hashes = seq.get(*info)
        raw = seq.OUT / (name + ".json")
        rows = ref.read(raw)["rows"]
        assert [r["id"] for r in rows] == ids
        assert [r["images"] for r in rows] == hashes
        for a, h in zip(x, hashes):
            b = np.stack([cv2.resize(v, (224, 224), interpolation=cv2.INTER_LINEAR) for v in a])
            assert seq.f.sha(b) == h
        collect(name, x, ids, raw, lk)


if __name__ == "__main__":
    run()
