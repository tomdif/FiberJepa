"""Estimate local motor coordinates directly from movement in a frozen JEPA latent.

Use only differences between pairs of embeddings and the commands between them.
The correction is odd in the embedding difference and vanishes at identical
embeddings. Calibration uses a separate subset of the original training replay.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .omni_v12_control import DirectJEPA, atomic_save, file_digest, save_json
from .omni_v12_evaluate import VisualAgent, evaluate, parser


def fit_map(x, y, l2=0.001):
    """Odd linear map with trace-scaled Tikhonov regularization."""
    x, y = x.double(), y.double()
    s = x.T @ x
    ridge = l2 * s.diag().mean().clamp_min(1e-9)
    return torch.linalg.solve(s + ridge * torch.eye(len(s), device=s.device, dtype=s.dtype), x.T @ y).float()


def reliability(estimate, actions):
    var = actions.square().mean(0).clamp_min(1e-9)
    return 1.0 - (estimate - actions).square().mean(0) / var


@torch.inference_mode()
def sample(model, cache, ids, n, generator, dev):
    frames, cmd, layout = cache
    x, y, gaps = [], [], []
    for i in range(0, n, 96):
        batch = min(96, n - i)
        ep = generator.choice(ids, batch)
        step = generator.integers(1, 10, size=batch)
        t = generator.integers(0, layout[1][ep] - step) if layout else generator.integers(0, 201 - step)
        valid = np.arange(9)[None, :] < step[:, None]
        pos = np.stack((t, t + step), 1)
        controls = t[:, None] + np.minimum(np.arange(9)[None, :], step[:, None] - 1)
        if layout:
            offset = layout[0][ep, None]
            rgb = frames[offset + pos]
            u = cmd[offset + controls]
        else:
            rgb = frames[ep[:, None], pos]
            u = cmd[ep[:, None], controls]
        z = model.encoder(torch.from_numpy(rgb).flatten(0, 1).to(dev)).view(batch, 2, -1)
        x.append((z[:, 1] - z[:, 0]).cpu())
        y.append(torch.from_numpy((u * valid[..., None]).sum(1)))
        gaps.append(torch.from_numpy(step))
    return torch.cat(x), torch.cat(y), torch.cat(gaps)


def fit(a):
    spec = json.loads(a.index.read_text())
    ck = torch.load(a.model, weights_only=True, map_location="cpu")
    if ck["meta"]["index_sha256"] != file_digest(a.index):
        raise ValueError("Training provenance mismatch")
    progress = json.loads((a.cache / "progress.json").read_text())
    if progress != {"split": file_digest(a.index), "processed": len(spec["splits"]["train"])}:
        raise ValueError("Replay mismatch")
    dev = torch.device(a.device)
    net = DirectJEPA(**ck["cfg"])
    net.load_state_dict(ck["state"])
    net.eval().to(dev, memory_format=torch.channels_last)
    layout = None
    if "lengths" in spec:
        lengths = np.asarray(spec["lengths"])
        layout = (lengths.cumsum() - lengths, lengths)
    cache = np.load(a.cache / "rgb.npy", "r"), np.load(a.cache / "actions.npy", "r"), layout
    g = np.random.default_rng(39287)
    ids = g.permutation(progress["processed"])
    x, y, _ = sample(net, cache, ids[256:], 16384, g, dev)
    vx, vy, step = sample(net, cache, ids[:256], 4096, g, dev)
    mat = fit_map(x, y)
    conf = reliability(vx @ mat, vy)
    radius = float(vx[step <= 4].norm(dim=1).median())
    info = dict(
        model_sha=file_digest(a.model),
        source=file_digest(Path(__file__)),
        task=spec["task"],
        r2=conf.tolist(),
        r2_near=reliability(vx[step <= 3] @ mat, vy[step <= 3]).tolist(),
        median_local_radius=radius,
        fit_pairs=len(x),
        diagnostic_pairs=len(vx),
    )
    if not torch.isfinite(mat).all() or radius <= 0:
        raise RuntimeError("Ill-conditioned metric")
    a.map.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(a.map, dict(matrix=mat, meta=info))
    save_json(a.map.with_suffix(".json"), info)
    print("Local action calibration", info, flush=True)


def correct(plan, delta, matrix, trust, radius, blend):
    # The weight decays for long jumps outside the local fit.
    near = torch.exp(-0.5 * (delta.norm() / radius).square())
    weight = trust * near * blend
    target = (delta @ matrix) / 3
    updated = plan + weight * (target.clamp(-1.0, 1.0) - plan)
    return updated.clamp(-1.0, 1.0)


def run(a):
    if not a.map.exists():
        fit(a)
    saved = torch.load(a.map, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    if meta["model_sha"] != file_digest(a.model) or meta["source"] != file_digest(Path(__file__)):
        raise RuntimeError("Learned metric does not match policy or code")

    class MotorCorrection(VisualAgent):
        @torch.inference_mode()
        def decide(self, rgb):
            z = self.encode(rgb)
            pred = self.model.commands(z, self.goal, torch.from_numpy(self.prev)[None].to(self.device))
            trust = ((torch.tensor(meta["r2"], device=self.device) - 0.30) / 0.65).clamp(0.0, 1.0)
            plan = correct(
                pred[0],
                self.goal - z,
                saved["matrix"].to(self.device),
                trust,
                meta["median_local_radius"],
                self.blend,
            )
            actions = (plan[: self.commit] * self.gain).clamp(-1.0, 1.0).cpu().numpy()
            if not np.isfinite(actions).all():
                raise RuntimeError("Nonfinite corrected action")
            self.prev = np.concatenate([self.prev, actions])[-self.model.history :]
            return actions

    MotorCorrection.__name__ = "MotorCorrection_" + file_digest(a.map)[:16]
    evaluate(a, agent_factory=MotorCorrection)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_cube"))
    p.set_defaults(blend=0.8)
    run(p.parse_args())
