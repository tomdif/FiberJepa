"""Same-recording retrieval on four simulated domains and real DROID commands.
There are always six candidates, randomly ordered independently per query.
Earlier labeled action blocks form a fixed, disjoint context. No hidden state,
trajectory pose, outcome label or camera calibration enters the estimator.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_foundation_eval as f
from . import omni_v12_motion_match as original
from . import omni_v12_recourse_eval as get
from . import omni_v12_reliability as reliability
from .omni_v12_cache import file_digest, save_json

ROOT = Path("scratch/v12_motion_input")
RAW = Path("/root/fiber-shape/data/hjepa/droid/droid_raw")
OUT = f.OUT.parent / "comparison/reliability"
DRAWS = 187104

real_sources = original.real_sources
recording = original.recording


@torch.inference_mode()
def row(net, ssl, images, cmd):
    assert images.shape == (5, 224, 224, 3) and cmd.shape[:2] == (4, 4)
    z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
    return reliability.check(net, z, torch.as_tensor(cmd, device=z.device).float().clamp(-1.0, 1.0))


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    f.seed(8435)
    net, ssl = get.load()
    paths = real_sources()
    simulated = {t: ROOT / f"results/multimodal/omni_v12/response_windows/{t}.json" for t in f.TASKS}
    real = [dict(trajectory=file_digest(file), video=file_digest(video)) for file, video in paths]
    OUT.mkdir(parents=True, exist_ok=True)
    plan = OUT / "plan.json"
    spec = dict(
        model=get.WEIGHT,
        source=file_digest(Path(__file__)),
        actor=file_digest(Path(reliability.__file__)),
        parent=file_digest(original.OUT / "plan.json"),
        provider=file_digest(Path(original.__file__)),
        loader=file_digest(Path(get.__file__)),
        domains=[*f.TASKS, "droid"],
        real=real,
        simulation={k: file_digest(p) for k, p in simulated.items()},
        n=[64, 64, 64, 64, 16],
        seed=DRAWS,
        clamp=[-1, 1],
        criterion="Development comparison with only the earliest four transitions for trust. Switch to the motion descriptor if mean forecast loss exceeds copying the last image and three or more of the four losses do so. Score using the original fixed predictions on disjoint later blocks. Compare with preserving world and shuffled motion. No use of camera, task, actuator dimension or downstream correctness when choosing.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for t, n in zip(spec["domains"], spec["n"], strict=True):
        target = OUT / t
        target.mkdir(exist_ok=True)
        tic = time.monotonic()
        if t in simulated:
            info = f.read(simulated[t])
            npz = ROOT / f"scratch/v12_response_windows/{t}.npz"
            assert file_digest(npz) == info["sha"]
            assert info["registry"] == file_digest(f.BASE / f"results/multimodal/omni_v12/fresh/{t}.json")
            with np.load(npz) as a:
                frames = a["rgb"]
                commands = a["commands"]
                assert a["episode"].tolist() == info["ids"] and a["offset"].tolist() == info["starts"]
        for i in range(n):
            out = target / f"case_{i:03}.json"
            if out.exists():
                assert f.read(out)["plan"] == lock
                continue
            if t in simulated:
                x, u, st = frames[i], commands[i], info["starts"][i]
            else:
                x, u, st = recording(*paths[i], i)
            old = original.OUT / t / f"case_{i:03}.json"
            prior = f.read(old)
            assert (
                prior["images"] == f.sha(x)
                and prior["actions"] == u.tolist()
                and prior["plan"] == spec["parent"]
            )
            data = row(net, ssl, x[:5], u[:4])
            data["original"] = file_digest(old)
            save_json(out, dict(plan=lock, domain=t, i=i, start=st, **data))
            if (i + 1) % 16 == 0:
                print(t, i + 1, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
