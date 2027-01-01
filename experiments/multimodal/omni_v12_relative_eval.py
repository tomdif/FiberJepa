"""Frozen representations for paired comparisons of action-conditioned motion.

All examples were seen in an earlier diagnostic, so these are exploratory.
The analytic two-way optical flow is an RGB-only comparison and does not
use the learned world model. It is always reported separately.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_foundation_eval as f
from . import omni_v12_motion_check as prior
from . import omni_v12_recourse_eval as get
from . import omni_v12_relative_motion as geometry
from .omni_v12_cache import file_digest, save_json

ROOT = prior.ROOT
DOMAINS = prior.DOMAINS
OUT = f.OUT.parent / "comparison/relative"


def optic(images):
    gray = [
        cv2.cvtColor(cv2.resize(x, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        for x in images
    ]

    def direction(a, b):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return flow - np.median(flow.reshape(-1, 2), 0)

    v = np.stack([direction(a, b) for a, b in zip(gray[:-1], gray[1:], strict=True)])
    u = np.stack([direction(a, b) for a, b in zip(gray[1:], gray[:-1], strict=True)])

    def vector(a):
        x = torch.from_numpy(a)
        return geometry.moments(x, x.square().sum(-1, keepdim=True))

    a, b = vector(v), vector(u)
    b[:, :4] = -b[:, :4]
    return (a + b).mul(0.5).asinh()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    f.seed(8435)
    net, ssl = get.load()
    files = {t: ROOT / f"results/multimodal/omni_v12/full_windows/{t}.json" for t in DOMAINS}
    OUT.mkdir(parents=True, exist_ok=True)
    source = prior.OUT / "plan.json"
    spec = dict(
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                motion_check=prior, relative_motion=geometry, recourse_eval=get, flux=geometry.movement
            ).items()
        },
        parent=file_digest(source),
        domains=DOMAINS,
        counts=f.read(source)["counts"],
        criterion="Exploratory same examples. Primary relative distances in frozen latent motion with tangent and antisymmetric flux. Compare posterior uncertainty, speed-only, correspondence shift and optical flow. Use only the original four anchor pairs for scaling and reliability. No score-based gating. All settings shared.",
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
            ref = prior.OUT / t / f"case_{i:03}.json"
            old = f.read(ref)
            assert (
                old["plan"] == spec["parent"] and old["images"] == f.sha(x) and old["actions"] == u.tolist()
            )
            raw = ssl.encode_rgb_world(torch.from_numpy(x))[1]
            z = net.vision_disreg.encode_patches(raw).float()
            fields = geometry.descriptor(z)
            fields["optical"] = optic(x)
            features = {k: t.cpu().tolist() for k, t in fields.items()}
            save_json(dst, dict(plan=lock, record=file_digest(ref), domain=t, i=i, features=features))
        print(t, len(frames), round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    run()
