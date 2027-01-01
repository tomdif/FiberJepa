"""Secondary public 16-trajectory comparison using unchanged frozen models."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_minimax as module
from .omni_v12_droid_arc import SEEDS, path, score
from .omni_v12_droid_grasp_cache import EXTRA, merge
from .omni_v12_droid_motion_pair import RESULT as PREVIOUS
from .omni_v12_droid_path_cache import UP, digest, load, save
from .omni_v12_droid_path_score import benchmark_answers, benchmark_inputs
from .omni_v12_droid_triangle import RESULT, lock
from .omni_v12_droid_turnaround import RESULT as LOOP


@torch.inference_mode()
def evaluate(panel, used):
    sys.path.insert(0, str(UP))
    from traj_metrics import frechet_skill_over_floor

    if panel == "bench":
        x, records = benchmark_inputs()
    else:
        x, gt, records = merge(EXTRA, "unseen" if panel == "unseen" else "reserve")
        assert set(records).isdisjoint(used)
    assert x.shape[1] == 2
    preds = {}
    for k in sorted(set(key.rsplit("_", 1)[0] for key in used)):
        root = RESULT if k in lock()["variants"] else PREVIOUS
        if k == "inverse":
            root = LOOP
        for s in SEEDS:
            model = module.Contact()
            ck = root / k / f"fit_{s}.pt"
            assert digest(ck) == used[f"{k}_{s}"]
            model.load_state_dict(torch.load(ck, weights_only=True, map_location="cpu"))
            model.eval()
            model.to("cuda", memory_format=torch.channels_last)
            torch.cuda.synchronize()
            tic = time.perf_counter()
            actions, c = [
                torch.cat(a).cpu().numpy()
                for a in zip(*(model(b.cuda())[:2] for b in torch.as_tensor(x).split(96)))
            ]
            preds[f"{k}_{s}"] = (path(c, actions), (time.perf_counter() - tic) * 1000 / len(x))
    if panel == "bench":
        gt = benchmark_answers()
    d = RESULT / panel
    save(
        d / "clips.json",
        dict(
            source=digest(Path(__file__)),
            metric=digest(UP / "traj_metrics.py"),
            models=digest(RESULT / "frozen.json"),
            gt=gt[..., :3].tolist(),
            records=records,
        ),
    )
    for name, (a, ms) in preds.items():
        skill, floor = score(a, gt)
        if panel == "bench":
            native = [frechet_skill_over_floor(b, r)[0] for b, r in zip(a, gt, strict=True)]
            np.testing.assert_allclose(skill, native, atol=1e-9)
        print(
            panel,
            name,
            len(gt),
            "mean",
            round(float(np.nanmean(skill)) * 100, 2),
            "median",
            round(float(np.nanmedian(skill)) * 100, 2),
        )
        save(
            d / f"{name}.json",
            dict(
                artifact=digest(d / "clips.json"),
                a=a[..., :3].tolist(),
                f=floor.tolist(),
                skill=[float(v) if np.isfinite(v) else None for v in skill],
                batch_ms=ms,
            ),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    spec = load(RESULT / "frozen.json")
    assert spec["protocol"] == digest(RESULT / "plan.json")
    evaluate("bench", spec["weights"])
