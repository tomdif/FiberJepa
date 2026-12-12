"""Train a calibrated motion indicator. Only developer and training clips are loaded."""

import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from fiber.motion import Evidence
from scripts.test_droid import clip_set
from scripts.train_droid import files


def subset(device):
    paths = files("train")
    rng = np.random.default_rng(246834)
    selected = []
    total = 0
    for p in paths:
        with np.load(p.with_suffix(".npz")) as d:
            u = d["actions"]
        mag = np.linalg.norm(np.cumsum(u[:, :, :3], axis=1), axis=-1).max(1)
        pick = np.flatnonzero((mag < 0.025) | (rng.random(len(mag)) < 0.12))
        selected.append((p, pick, mag[pick]))
        total += len(pick)
    images = torch.empty(total, 2, 128, 128, 3, dtype=torch.uint8, device=device)
    y = np.empty(total, np.float32)
    i = 0
    for p, j, t in selected:
        x = np.load(p.with_suffix(".npy"), mmap_mode="r")
        z = np.array(x[j[:, None], [0, -1]])
        images[i : i + len(t)].copy_(torch.from_numpy(z))
        y[i : i + len(t)] = t
        i += len(t)
    assert i == total
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    print("selected", total, "static", sum(y < 0.005), flush=True)
    return images, torch.as_tensor(y, device=device), digest


def train(steps=5000, bs=128, device="cuda", seed=400, lr=0.002):
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    t = time.monotonic()
    x, y, digest = subset(device)
    rgb, u, ids = clip_set("dev")
    dev = torch.as_tensor(rgb, device=device)
    mag = np.linalg.norm(np.cumsum(u[:, :, :3], axis=1), axis=-1).max(1)
    quiet = mag < 0.005
    print(
        "dev",
        len(mag),
        "static",
        quiet.sum(),
        "loaded in",
        round(time.monotonic() - t, 2),
        flush=True,
    )
    m = Evidence().to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(m).requires_grad_(False).eval()

    def floats(net):
        return [x for x in net.state_dict().values() if x.dtype == torch.float32]

    avg, live = floats(ema), floats(m)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.02, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.08, cycle_momentum=False)
    rare = torch.where(y < 0.005)[0]

    def gradient():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x), (bs - bs // 8,), device=device)
        j = rare[torch.randint(len(rare), (bs // 8,), device=device)]
        idx = torch.cat([i, j])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = m.loss(x[idx], y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        return stats

    out = Path("models/droid_motion.pt")
    log = []
    cap = None
    for i in range(steps):
        if i == 10:
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                vector = gradient()
        if cap is None:
            vector = gradient()
        else:
            cap.replay()
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, live, max(0.02, 1.0 / (i + 1)))
            if i % 500 == 0 or i == steps - 1:
                prob = torch.cat([ema(q) for q in dev.split(256)]).sigmoid().cpu().numpy()[:, 1]
                v = np.log10(np.maximum(0.000001, prob[quiet]))
                report = dict(
                    step=i,
                    seconds=time.monotonic() - t,
                    loss=vector.cpu().tolist(),
                    quiet_log10=v.tolist(),
                    gated=int((prob < 0.5).sum()),
                    missed=int((prob[quiet] > 0.5).sum()),
                )
                print(
                    i,
                    round(report["seconds"], 1),
                    "quiet",
                    v.round(2),
                    "held",
                    report["gated"],
                    "miss",
                    report["missed"],
                    flush=True,
                )
                assert np.isfinite(prob).all()
                log.append(report)
                torch.save(
                    dict(
                        model=ema.state_dict(),
                        steps=steps,
                        step=i,
                        seed=seed,
                        manifest=digest,
                        count=len(x),
                        bs=bs,
                        log=log,
                        lr=lr,
                    ),
                    out.with_suffix(".part"),
                )
                out.with_suffix(".part").replace(out)
    np.savez_compressed("results/droid/dev/motion.npz", ids=ids, motion=mag, prob=prob)


if __name__ == "__main__":
    train()
