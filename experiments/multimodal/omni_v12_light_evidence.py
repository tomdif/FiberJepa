"""Separate observed and inferred evidence without changing the frozen actor.

Both residual heads have the same parameters, starting weights, minibatches,
target positions and update count. With only genuine observations the second
slot duplicates the first. With inferred views it contains a second frozen
fusion state constructed entirely from relighting the first two observations.
"""

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import omni_v12_light_predict as probe
from .omni_v12_cache import file_digest, save_json
from .omni_v12_light_predict import base, enc, training

OUT = training.OUT.parent / "light_evidence"
WEIGHTS = Path("scratch/v12_light_evidence")
MODES = ["two_only", "separated"]
STEPS = 1600
BATCH = 36
SEED = 54023428


class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(2 * enc.C, enc.C, 1),
            enc.Block(1),
            enc.Block(2),
            enc.Block(1),
            nn.Conv2d(enc.C, enc.C, 1),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, observed, aux):
        if observed.shape != aux.shape:
            raise ValueError("Unmatched spatial grids")
        return observed + self.res(
            torch.cat((observed, aux), 1).contiguous(memory_format=torch.channels_last)
        )


def order(i):
    # Always use orthogonal first views. Withhold four lights from all inputs.
    first = [4 + i % 4, 4 + (i + 1) % 4]
    pick = 0 if (i // 4) % 2 == 0 else 8
    extra = [j for j in range(4, 8) if j not in first] + [pick + j for j in range(4)]
    query = [j for j in range(12) if j not in first + extra]
    return first + extra + query


@torch.no_grad()
def render():
    ref, frames, cfg = training.dataset()
    # JSON represents each (row, frame) pair as a two-element list.
    cfg["selected"] = [list(pair) for pair in cfg["selected"]]
    # Verify exactly the original training pixels.
    for s in training.FITS:
        assert cfg == base.f.read(training.OUT / str(s) / "plan.json")["inputs"]
    seq = torch.tensor([order(i) for i in range(training.N)], device=frames.device)
    assert (seq.sort(1).values == torch.arange(12, device=seq.device)).all()
    rgb = frames[torch.arange(len(frames), device=seq.device)[:, None], seq]
    obs = rgb[:, :2].cpu().numpy()
    ref_cpu = ref.cpu().numpy()
    virt = np.empty((len(ref), 6, 64, 64, 3), dtype=np.uint8)
    for i in range(len(ref)):
        p = [training.PROGRAM[j] for j in order(i)]
        virt[i] = probe.extrapolate(ref_cpu[i], obs[i], p[:2], p[2:8], SEED + i)
    dirs = enc.directions(training.PROGRAM).cuda()[seq]
    return (
        ref,
        rgb[:, :2].contiguous(),
        torch.from_numpy(virt).cuda(),
        rgb[:, 8:].contiguous(),
        dirs,
        base.f.sha(virt),
    )


@torch.no_grad()
def cache(model, frozen, data):
    ref, obs, virt, y, dirs, _ = data

    def chunks():
        for i in range(0, len(ref), 12):
            sl = slice(i, i + 12)
            z = enc.features(model, ref[sl], obs[sl])
            u = enc.features(model, ref[sl], virt[sl])
            a = frozen.fuse(z, dirs[sl, :2])
            b = frozen.fuse(u, dirs[sl, 2:8])
            target = enc.features(model, ref[sl], y[sl])
            yield a.half(), b.half(), target.half(), dirs[sl, 8:]

    return tuple(torch.cat(v, 0) for v in zip(*chunks(), strict=True))


def train(fit, mode, arrays, parent, weights, key):
    folder = OUT / str(fit) / mode
    folder.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    file = WEIGHTS / f"{mode}_{fit}.pt"
    spec = folder / "plan.json"
    assert not spec.exists() and not file.exists()
    seed = SEED + fit
    torch.manual_seed(seed)
    net = Update().train().to("cuda", memory_format=torch.channels_last)
    parent.eval().requires_grad_(False)
    optim = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.01, fused=True)
    save_json(
        spec,
        dict(
            code=file_digest(Path(__file__)),
            forecast=file_digest(Path(probe.__file__)),
            training=file_digest(Path(training.__file__)),
            parent=weights,
            mode=mode,
            fit=fit,
            seed=seed,
            virtual=key,
            steps=STEPS,
            batch=BATCH,
            params=sum(x.numel() for x in net.parameters()),
            pairs=[order(i) for i in range(8)],
            protocol="Freeze the shared multi-view encoding and query predictor. Add a residual to its grid using the observed grid and either that grid again or a separate grid from six virtual lights inferred from the first two captures. Train to predict four other settings from the same replay under identical batches. Only the provenance of the auxiliary grid differs. Every source represented equally in every update.",
        ),
    )
    lock = file_digest(spec)
    tic = time.monotonic()
    first, second, target, dirs = arrays
    off = torch.arange(9, device="cuda")[:, None] * training.PER
    rows = []
    curves = []
    stat = 0.0
    for i in range(1, STEPS + 1):
        r = (off + torch.randint(training.PER, (9, BATCH // 9), device="cuda")).flatten()
        q = torch.randint(4, (BATCH,), device="cuda")
        rows.append(torch.stack([r, q], 1).int())
        h = first[r].float()
        extra = second[r].float() if mode == "separated" else h
        y = target[r, q].float()
        optim.param_groups[0]["lr"] = (
            0.0008 * min(1.0, i / 80) * (0.05 + 0.95 * math.cos(0.5 * math.pi * i / STEPS) ** 2)
        )
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(h, extra)
            pred = parent.forecast(z, dirs[r, q])
        loss = (pred.float() - y).square().mean() / y.square().mean().clamp_min(0.00001)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        optim.step()
        stat = stat + loss.detach()
        if i % 200 == 0:
            val = float(stat) / 200
            assert np.isfinite(val)
            curves.append([i, val, time.monotonic() - tic])
            print(fit, mode, i, round(val, 5), round(curves[-1][-1], 1), flush=True)
            stat = 0.0
    base.core.atomic_save(file, dict(plan=lock, state=net.cpu().state_dict()))
    save_json(
        folder / "score.json",
        dict(
            plan=lock,
            sha=file_digest(file),
            curves=curves,
            draw=hashlib.sha256(torch.stack(rows).cpu().numpy().tobytes()).hexdigest(),
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.24)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    tic = time.monotonic()
    data = render()
    print("ready", round(time.monotonic() - tic, 2), flush=True)
    for s in training.FITS:
        model, parent, keys = probe.load(s)
        samples = cache(model, parent, data)
        for mode in MODES:
            train(s, mode, samples, parent, keys, data[-1])
        del samples
