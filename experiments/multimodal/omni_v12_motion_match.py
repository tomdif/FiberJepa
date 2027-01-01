"""Same-recording retrieval on four simulated domains and real DROID commands.
There are always six candidates, randomly ordered independently per query.
Earlier labeled action blocks form a fixed, disjoint context. No hidden state,
trajectory pose, outcome label or camera calibration enters the estimator.
"""

import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from . import omni_v12_flux as calculator
from . import omni_v12_foundation_eval as f
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

ROOT = Path("scratch/v12_motion_input")
RAW = Path("/root/fiber-shape/data/hjepa/droid/droid_raw")
OUT = f.OUT.parent / "comparison/motion_match"
DRAWS = 187104


def real_sources():
    x = []
    for file in sorted(RAW.rglob("trajectory.h5")):
        (video,) = file.parent.rglob("*.mp4")
        x.append((file, video))
    assert len(x) == 16
    return x


def recording(file, video, i):
    with h5py.File(file, "r") as stream:
        vel = stream["action/cartesian_velocity"][:]
        grip = stream["action/gripper_position"][:].reshape(-1, 1)
    a = np.concatenate([vel, 1.0 - 2.0 * grip], axis=-1).astype(np.float32)
    cap = cv2.VideoCapture(str(video))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n + 1 == len(a)
        length = (n + 1) // 2
        start = int(np.random.default_rng(DRAWS + i).integers(length - 40))
        selected = []
        for k in range((start + 40) * 2 + 1):
            ok, im = cap.read()
            assert ok
            if k >= start * 2 and (k - start * 2) % 8 == 0:
                selected.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy())
    finally:
        cap.release()
    cmd = a[start * 2 : start * 2 + 80].reshape(10, 4, 2, 7).mean(2)
    return np.stack(selected), cmd, start


@torch.inference_mode()
def row(net, ssl, images, cmd, i):
    assert images.shape == (11, 224, 224, 3) and images.dtype == np.uint8
    assert np.isfinite(cmd).all() and cmd.shape[:2] == (10, 4)
    z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
    rng = np.random.default_rng(DRAWS + 53197 + i)
    order = np.stack([rng.permutation(6) for _ in range(6)])
    u = torch.as_tensor(cmd, device=z.device).float().clamp(-1, 1)
    records = []
    for j, perm in enumerate(order):
        idx = j + 4
        options = torch.cat((u[:4], u[4:][torch.as_tensor(perm, device=u.device)]))
        inputs = torch.cat((z[:5], z[idx : idx + 1]), 0)
        forecast = calculator.anticipate(net, inputs, options)
        score = calculator.errors(z[idx : idx + 1], z[idx + 1 : idx + 2], forecast)
        records.append(score)
    matrices = {k: torch.stack([x[k] for x in records]).cpu() for k in records[0]}
    answers = torch.as_tensor(order.argsort(1).diagonal().copy())
    assert all(v.shape == (6, 6) and v.isfinite().all() for v in matrices.values())
    return dict(
        images=f.sha(images),
        actions=cmd.tolist(),
        order=order.tolist(),
        answers=answers.tolist(),
        scores={k: v.tolist() for k, v in matrices.items()},
        credit={k: calculator.credit(v, answers).tolist() for k, v in matrices.items()},
    )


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
        actor=file_digest(Path(calculator.__file__)),
        loader=file_digest(Path(get.__file__)),
        domains=[*f.TASKS, "droid"],
        real=real,
        simulation={k: file_digest(p) for k, p in simulated.items()},
        n=[64, 64, 64, 64, 16],
        seed=DRAWS,
        clamp=[-1, 1],
        criterion="Four prior command blocks fit a visual motion basis. Then six disjoint blocks per recording are randomly permuted for each prediction. Compare flux with paired control scrambled, opposite, direct latent delta transfer and v10 forward. Fractional tie credit. Same frozen model and one evaluator across domains. DROID uses logged Cartesian velocity, one minus twice the gripper position, ordinal frame alignment, two commands averaged per observation step. This is an offline development proxy. No simulator state or robot execution.",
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
            data = row(net, ssl, x, u, i)
            save_json(out, dict(plan=lock, domain=t, i=i, start=st, **data))
            if (i + 1) % 16 == 0:
                print(t, i + 1, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
