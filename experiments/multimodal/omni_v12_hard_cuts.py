"""A hard cut between two RGB samples, without a shared boundary time."""

from pathlib import Path

import cv2
import numpy as np

from . import omni_v12_continuity_images as ref
from . import omni_v12_optic_blocks as feat
from .omni_v12_cache import file_digest, save_json

CACHE = Path("scratch/v12_hard_cuts")
OUT = ref.OUT.parent / "hard_cuts"


def groups():
    v = [[f"extra_batch{i}_{s}" for s in ref.ref.VIEWS] for i in range(2)] + [
        ["extra_libero_rgb", "extra_libero_wrist"]
    ]
    for p in ("", "later_"):
        v += [[p + f"batch{i}_{s}" for s in ("exterior", "wrist")] for i in range(2)]
        v += [[p + "libero_rgb", p + "libero_wrist"]]
    return v + [["bridge_primary", "bridge_wrist"]]


def load(name, src, extra):
    rec = feat.read(ref.OUT / (name + ".json"))
    if name.startswith("extra_"):
        key = name[6:]
        x, u = ref.ref.get(key, extra[key])
        ids = extra[key]["ids"]
    else:
        x, u, ids, _ = ref.seq.get(*src[name])
    assert rec["ids"] == ids
    y = np.stack([ref.ref.method.resize(row[:5]) for row in x])
    assert rec["starts"] == [ref.seq.f.sha(j) for j in y]
    return ids, u, np.stack([[cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in row[3:5]] for row in y])


def run():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    src = ref.seq.files()
    extra = ref.ref.sources()
    versions = [file_digest(Path(v.__file__)) for v in (ref, feat, ref.ref, ref.seq)]
    p = feat.read(ref.OUT / "plan.json")
    assert versions[0] == p["code"] and versions[1] == feat.read(feat.ROOT / "plan.json")["code"]
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    plan = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        source=file_digest(ref.OUT / "plan.json"),
        versions=versions,
        groups=groups(),
        cv2=cv2.__version__,
        criterion="Compare prior synchronized views with a true stream change. Use only images 0,1,2,3 from the old view and 4 onward from the current view for all tested controller inputs. Recompute the fourth flow feature across the discontinuity. Predeclared threshold and Retain correction stay frozen. Also include the initial relative-jump rule, no correction and a control that zeros only the fourth flow feature under the calibrated trigger. No new training or source-specific logic. All primary switched recordings are repeated offline comparisons.",
    )
    if plan.exists():
        assert feat.read(plan) == spec
    else:
        save_json(plan, spec)
    for i, group in enumerate(groups()):
        label = OUT / f"pack_{i}.json"
        f = CACHE / f"pack_{i}.npz"
        if label.exists():
            assert feat.read(label)["plan"] == file_digest(plan) and feat.read(label)["sha"] == file_digest(f)
            continue
        records = [load(name, src, extra) for name in group]
        n = min(len(ids) for ids, _, _ in records)
        first, cmd, _ = records[0]
        assert all(ids[:n] == first[:n] and np.array_equal(cmd[:n], u[:n]) for ids, u, x in records)
        # Current camera, earlier camera, sample. Include the diagonal for an exact check.
        result = np.stack(
            [
                np.stack(
                    [
                        np.stack([feat.field(frame[0], obs[1]) for frame, obs in zip(past[:n], cur[:n])])
                        for _, _, past in records
                    ]
                )
                for _, _, cur in records
            ]
        )
        assert result.shape == (len(group), len(group), n, 7, 7, 8) and np.isfinite(result).all()
        assert not f.exists()
        tmp = f.with_suffix(".part.npz")
        np.savez_compressed(tmp, flow=result, episode=first[:n])
        tmp.rename(f)
        save_json(
            label,
            dict(
                plan=file_digest(plan),
                sha=file_digest(f),
                group=group,
                n=n,
                inputs=[file_digest(ref.OUT / (k + ".json")) for k in group],
            ),
        )
        print(i, n, flush=True)


if __name__ == "__main__":
    run()
