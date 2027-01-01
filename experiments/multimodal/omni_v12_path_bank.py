"""Encode two ends of replay windows once for all shared training runs.

Window labels consist only of executed actions. Keep the two images 25
commands apart. No time from the evaluation manifest is used for fitting.
"""

import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_dense_clear as base
from . import omni_v12_trajectory as tr
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read

FITS = (3072, 3073, 3074)
TASKS = tr.TASKS
BANK = ROOT / "comparison/path_bank"
FILES = ROOT / "path_bank"
N = 16384
V = 1024
BATCH = 128
SOURCE = 984163


def draw(lengths, valid, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(valid)
    ncheck = max(len(perm) // 12, 1)
    ids = np.concatenate((rng.choice(perm[ncheck:], N), rng.choice(perm[:ncheck], V)))
    t = rng.integers(0, lengths[ids] - 25)
    assert np.all(t + 25 < lengths[ids]) and not set(ids[:N]) & set(ids[N:])
    return ids, t


def fetch(pool, ids, t):
    (x, u), (offsets, lengths), valid = pool
    assert np.isin(ids, valid).all() and np.all(t >= 0) and np.all(t + 25 < lengths[ids])
    k = t[:, None] + np.array([0, 25])
    j = t[:, None] + np.arange(-5, 25)
    if x.ndim == 5:
        images = x[ids[:, None], k]
        cmd = u[ids[:, None], j.clip(min=0)]
    else:
        images = x[offsets[ids, None] + k]
        cmd = u[offsets[ids, None] + j.clip(min=0)]
    cmd = cmd.astype(np.float32, copy=True)
    cmd[j < 0] = 0.0
    assert np.isfinite(cmd).all()
    return images, cmd


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.06)
    torch.backends.cudnn.allow_tf32 = False
    BANK.mkdir(parents=True, exist_ok=True)
    FILES.mkdir(parents=True, exist_ok=True)
    handle = (BANK / ".lock").open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    models = {}
    parents = {}
    for fit in FITS:
        base.preflight(Path("scratch/CLEAR-LeWM"), fit)
        net, cert = base.direct.get_model(fit, "integral", 9600)
        models[fit] = net.cuda().eval()
        parents[str(fit)] = cert["sha"]
    start = time.monotonic()
    for pos, task in enumerate(TASKS):
        dst = FILES / f"{task}.pt"
        receipt = BANK / f"{task}.json"
        if receipt.exists():
            info = read(receipt)
            assert (
                info["sha"] == file_digest(dst)
                and info["source"] == file_digest(Path(__file__))
                and info["parents"] == parents
            )
            continue
        assert not dst.exists()
        pool = tr.data(task)
        (_, u), (_, lengths), valid = pool
        ids, t = draw(lengths, valid, SOURCE + pos)
        # Read neighboring pages together and restore original draw order.
        order = np.lexsort((t, ids))
        frames = {fit: torch.empty(len(ids), 2, 256) for fit in FITS}
        commands = torch.empty(len(ids), 30, u.shape[-1])
        fingerprint = hashlib.sha256()
        for step, j in enumerate(np.split(order, len(ids) // BATCH)):
            img, act = fetch(pool, ids[j], t[j])
            fingerprint.update(img.tobytes())
            commands[j] = torch.from_numpy(act)
            y = torch.from_numpy(img.reshape(-1, 112, 112, 3)).cuda()
            for fit in FITS:
                frames[fit][j] = models[fit].encoder(y).reshape(-1, 2, 256).cpu()
            if step % 32 == 0:
                print(task, step, len(order) // BATCH, round(time.monotonic() - start, 2), flush=True)
        assert all(torch.isfinite(x).all() for x in frames.values())
        tr.core.atomic_save(
            dst, dict(commands=commands, frames=frames, ids=torch.tensor(ids), t=torch.tensor(t))
        )
        index = ROOT / task / "index.json"
        episodes = np.asarray(read(index)["splits"]["train"])[ids]
        panels = ROOT / "pfi" / task / "panels.json"
        assert set(episodes) <= set(read(panels)["train"])
        info = dict(
            task=task,
            parents=parents,
            source=file_digest(Path(__file__)),
            modules={
                k: file_digest(Path(__file__).with_name(f"omni_v12_{k}.py"))
                for k in (
                    "trajectory",
                    "dense_clear",
                    "integral_eval",
                    "shared_rgb",
                    "control",
                    "integral",
                    "pfi_split",
                )
            },
            panels=file_digest(panels),
            index=file_digest(index),
            seed=SOURCE + pos,
            n=N,
            check=V,
            axes=int(u.shape[-1]),
            episodes=episodes.tolist(),
            index_ids=ids.tolist(),
            time=t.tolist(),
            history=5,
            duration=25,
            sha=file_digest(dst),
            actions=hashlib.sha256(commands.numpy().tobytes()).hexdigest(),
            rgb=fingerprint.hexdigest(),
            peak=torch.cuda.max_memory_allocated(),
            seconds=time.monotonic() - start,
            torch=str(torch.__version__),
        )
        save_json(receipt, info)
        print("saved", task, info["sha"], round(info["seconds"], 2), flush=True)
        del pool, u, frames, commands


if __name__ == "__main__":
    run()
