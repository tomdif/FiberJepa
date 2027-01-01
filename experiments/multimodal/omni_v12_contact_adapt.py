"""Small-sample contact adaptation on disjoint calibration tasks.
Rotate both the body-attached distance field and the action sequence. Estimate
the camera rotation from observed motion of the tip. No world label, material
information or score reaches the dynamics network.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_contact_calibration as record
from . import omni_v12_inertia as prior
from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_calibration import OUT, ROOT
from .omni_v12_control import atomic_save
from .omni_v12_cycle import read
from .omni_v12_fixed import estimate_rotation
from .omni_v12_inertia_views import View


def gather(j):
    root = ROOT / f"c{j}"
    cfg = read(root / "plan.json")
    assert cfg["source"] == file_digest(Path(record.__file__))
    hist = []
    files = []
    for k, s in enumerate(cfg["manifest"]["accepted_seeds"]):
        p = OUT / f"c{j}_{k}.npz"
        note = root / f"probe_{k}.json"
        r = read(note)
        assert r["seed"] == s and r["sha"] == file_digest(p) and r["plan"] == file_digest(root / "plan.json")
        files.append(file_digest(note))
        with np.load(p) as data:
            x, g, u = data["images"], data["goal"], data["actions"]
        v = View(x[0], g)
        if not v.ok:
            continue
        states = [v.previous] + [v.sense(im) for im in x[1:]]
        if any(z is None for z in states):
            continue
        z = np.stack(states)
        p = np.diff(z[:, :2], axis=0)
        # Camera estimate pools non-clipped increments from the whole support clip.
        reg = 12.94 * u + 4.87 * np.vstack((np.zeros((1, 2)), u[:-1]))
        good = (np.max(np.abs(z[1:, :2] - 111.5), 1) < 98) & (np.linalg.norm(reg, axis=1) > 1.0)
        rot = estimate_rotation(reg[good], p[good]) if good.any() else estimate_rotation(u[:1], p[:1])
        hist.append((z, u @ rot, v.template, v.rg))
    assert len(hist) >= 18
    return tuple(np.stack(q).astype(np.float32) for q in zip(*hist, strict=True)), files


def augment(data):
    z, u, grid, rg = data
    seq = []
    for a in range(4):
        for flip in [1, -1]:
            m = np.linalg.matrix_power(np.array([[0.0, 1.0], [-1.0, 0.0]]), a) @ np.diag([1, flip])
            p = z.copy()
            p[:, :, :4] = ((z[:, :, :4].reshape(len(z), -1, 2) - 111.5) @ m + 111.5).reshape(len(z), -1, 4)
            p[:, :, 4] *= flip
            g = np.rot90(grid, -a, axes=(2, 3)).copy()
            if flip < 0:
                g = np.flip(g, axis=2).copy()
            g[:, 1:] = np.einsum("nchw,cd->ndhw", g[:, 1:], m)
            seq.append((p, u @ m, g, rg))
    return tuple(
        torch.tensor(np.concatenate(q), dtype=torch.float32, device="cuda") for q in zip(*seq, strict=True)
    )


def fit(s, mode):
    torch.manual_seed(s)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _, rec = prior.load(s)
    torch.set_float32_matmul_precision("high")
    all_data = [gather(j) for j in range(5)]
    new = [augment(a) for a, _ in all_data]
    for j in range(5):
        model, _ = prior.load(s)
        model.cuda().train()
        folder = ROOT / f"{mode}_{s}/c{j}"
        folder.mkdir(exist_ok=True, parents=True)
        out = folder / "model.pt"
        lock = folder / "fit.json"
        if lock.exists():
            assert read(lock)["sha"] == file_digest(out) and read(lock)["input"]["source"] == file_digest(
                Path(__file__)
            )
            continue
        z, u, grids, rg = new[j]
        v = F.pad(torch.diff(z, dim=1), (0, 0, 2, 0))
        u = F.pad(u, (0, 0, 1, 0))
        valid = (v[:, 2:, 2:4].norm(dim=2) < 30) & (v[:, 2:, 4].abs() < 1.0)
        ix, t = valid.nonzero(as_tuple=True)
        steps = 320 if mode == "adapt" else 80
        meta = dict(
            seed=s,
            base=rec,
            mode=mode,
            collection=all_data[j][1],
            source=file_digest(Path(__file__)),
            context=j,
            valid=len(ix) // 8,
            steps=steps,
            batch=256,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.00018, weight_decay=0.02, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1.0e-5)
        for it in range(steps):
            q = torch.randint(len(ix), (256,), device=z.device)
            i, k = ix[q], t[q]
            pred = model(z[i, k], v[i, k + 1], v[i, k], u[i, k], u[i, k + 1], rg[i], grids[i])
            loss = F.smooth_l1_loss(pred / model.unit, v[i, k + 2] / model.unit, beta=0.045)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        atomic_save(out, dict(state=model.eval().state_dict(), meta=meta))
        save_json(lock, dict(input=meta, sha=file_digest(out)))
        print(mode, s, j, len(ix) // 8, float(loss.detach()), flush=True)


def restore(s, j, mode):
    folder = ROOT / f"{mode}_{s}/c{j}"
    meta = read(folder / "fit.json")
    assert meta["sha"] == file_digest(folder / "model.pt") and meta["input"]["source"] == file_digest(
        Path(__file__)
    )
    m = prior.Kinetics()
    m.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True)["state"])
    return m.eval(), meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--mode", choices=["adapt", "light"], required=True)
    a = p.parse_args()
    fit(a.seed, a.mode)
