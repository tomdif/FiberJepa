"""Out-of-sample check for action-conditioned motion matching.
An estimator sees a four-transition prefix and six command choices per query.
All policies are scored on the same disjoint suffix. The two physical views
correspond to the same real trajectories and cannot be counted as independent.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_foundation_eval as f
from . import omni_v12_motion_match as study
from . import omni_v12_recourse_eval as get
from . import omni_v12_reliability as test
from .omni_v12_cache import file_digest, save_json

ROOT = Path("scratch/v12_match_extra")
OUT = f.OUT.parent / "comparison/motion_check"
DOMAINS = [*f.TASKS, "droid1", "droid2"]


def conservative(copy, distances):
    assert copy.shape == (4,) and distances.shape == (4, 4)
    observed = distances.diagonal()
    veto = (observed > copy).sum() >= 3 and observed.sum() > 2.0 * copy.sum()
    return "flux" if veto else "world"


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    f.seed(8435)
    net, ssl = get.load()
    files = {t: ROOT / f"results/multimodal/omni_v12/full_windows/{t}.json" for t in DOMAINS}
    OUT.mkdir(parents=True, exist_ok=True)
    spec = dict(
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                motion_match=study, reliability=test, recourse_eval=get, flux=study.calculator
            ).items()
        },
        domains=DOMAINS,
        files={k: file_digest(v) for k, v in files.items()},
        counts={k: len(f.read(v)["ids"]) for k, v in files.items()},
        criterion="Fixed after the first 64 simulated and 16 physical development clips. Primary uses the frozen v10 world unless three of four earlier predictions are worse than copying AND total error is over double copy. Check all eligible recordings with no overlap in retrieval examples. Preserve world at both domain and example level including ties. Maintain paired view clusters. Previous switch, flux, dense, scrambled, opposite and rotated controls. Score only at end. All simulated domains and both real views get one rule and one checkpoint.",
    )
    plan = OUT / "plan.json"
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for t in DOMAINS:
        dest = OUT / t
        dest.mkdir(exist_ok=True)
        desc = f.read(files[t])
        npz = ROOT / f"scratch/v12_full_windows/{t}.npz"
        assert file_digest(npz) == desc["sha"]
        with np.load(npz, allow_pickle=False) as a:
            frames = a["rgb"]
            commands = a["commands"]
            assert a["episode"].tolist() == desc["ids"] and a["offset"].tolist() == desc["starts"]
        assert len(frames) == len(commands) == spec["counts"][t]
        tic = time.monotonic()
        for i, (x, u) in enumerate(zip(frames, commands, strict=True)):
            dst = dest / f"case_{i:03}.json"
            if dst.exists():
                assert f.read(dst)["plan"] == lock
                continue
            anchor = net.vision_disreg.encode_patches(
                ssl.encode_rgb_world(torch.from_numpy(x[:5]))[1]
            ).float()
            report = test.check(
                net, anchor, torch.as_tensor(u[:4], device=anchor.device).float().clamp(-1.0, 1.0)
            )
            selection = conservative(torch.tensor(report["copy"]), torch.tensor(report["distances"]))
            record = study.row(net, ssl, x, u, i)
            save_json(
                dst,
                dict(
                    plan=lock,
                    domain=t,
                    i=i,
                    episode=desc["ids"][i],
                    start=desc["starts"][i],
                    trust=report,
                    selection=selection,
                    **record,
                ),
            )
        print(t, len(frames), round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    run()
