"""Learn one representation for a variable number of illuminations.

Take a texture from each of nine sources in equal proportions. Extrude
random surfaces independently of source, episode and command. Only the
renderer has access to synthetic heights. No gradients update the controller.
"""

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_illumination as enc
from . import omni_v12_shadow_rays as ray
from . import omni_v12_way_eval as base
from .omni_v12_cache import file_digest, save_json

data = base.fitcode.data
FITS = base.fitcode.FITS
OUT = base.OUT.parent / "light_fusion"
WEIGHTS = Path("scratch/v12_light_fusion")
PER = 384
N = PER * 9
BATCH = 36
STEPS = 2400
PROGRAM = [(k, e) for e in (14.0, 34.0, 56.0) for k in range(4)]
SEED = 12780119


def surface(rng, n):
    y, x = np.mgrid[:64, :64]
    z = np.zeros((n, 64, 64), np.float32)

    def rand(a, b):
        return rng.uniform(a, b, (n, 1, 1)).astype(np.float32)

    count = rng.integers(1, 6, (n, 1, 1))
    for j in range(5):
        theta = rand(-np.pi, np.pi)
        dx, dy = x - rand(8, 56), y - rand(8, 56)
        a = (np.cos(theta) * dx + np.sin(theta) * dy) / rand(3.0, 11.0)
        b = (np.cos(theta) * dy - np.sin(theta) * dx) / rand(3.0, 11.0)
        mask = np.where(rand(0, 1) > 0.5, a * a + b * b < 1, np.maximum(abs(a), abs(b)) < 1)
        np.maximum(z, mask * (j < count) * rand(2.5, 16.0), out=z)
    return z


@torch.no_grad()
def dataset():
    (x, _, _), groups, index = data.replay()
    rng = np.random.default_rng(SEED)
    info = []
    off = 0
    for size in groups:
        ids = off + rng.choice(size, PER, replace=False)
        info.extend(list(zip(ids.tolist(), rng.integers(0, 11, PER).tolist(), strict=True)))
        off += size
    assert len(info) == N and len(groups) == 9
    i, j = torch.tensor(info, device=x.device).T
    rgb = F.interpolate(x[i, j].permute(0, 3, 1, 2).float(), size=(64, 64), mode="area").permute(0, 2, 3, 1)
    # Bound albedos for a measurable response without clipping.
    rgb = (rgb * 0.59 + 58).cpu().numpy()
    del x
    ref = torch.empty((N, 64, 64, 3), device="cuda", dtype=torch.uint8)
    frames = ref.new_empty((N, len(PROGRAM), 64, 64, 3))
    for i in range(0, N, 48):
        sl = slice(i, i + 48)
        h = surface(rng, 48)
        a, b = ray.render(h, rgb[sl], PROGRAM, SEED + i, noise=2.0, spread=1.0)
        ref[sl].copy_(torch.from_numpy(a))
        frames[sl].copy_(torch.from_numpy(np.swapaxes(b, 0, 1)))
    return (
        ref,
        frames,
        dict(
            index=index,
            groups=groups,
            selected=info,
            reference=base.f.sha(ref.cpu().numpy()),
            rgb=base.f.sha(frames.cpu().numpy()),
        ),
    )


def train(fit, ref, frames, inputs):
    path = OUT / str(fit)
    ckpt = WEIGHTS / f"fusion_{fit}.pt"
    path.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    p = path / "plan.json"
    assert not ckpt.exists() and not p.exists()
    tic = time.monotonic()
    seed = 838012 + fit
    torch.manual_seed(seed)
    original, key, _ = base.load_net(fit)
    teacher = original.encoder.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    net = enc.Illuminate().to("cuda", memory_format=torch.channels_last).train()
    spec = dict(
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(__file__).with_name("omni_v12_" + k + ".py"))
            for k in [
                "way_eval",
                "way_fit",
                "way_guide",
                "branch_fit",
                "control",
                "coherence",
                "shadow_rays",
                "illumination",
            ]
        },
        program=PROGRAM,
        seed=seed,
        fit=fit,
        source=data.PARENT,
        render_seed=SEED,
        parent=key,
        inputs=inputs,
        per=PER,
        steps=STEPS,
        batch=BATCH,
        params=sum(q.numel() for q in net.parameters()),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        protocol="One shared set encoder per fit. Frozen nine-source teacher features from a lit frame relative to an overhead reference. Withhold one light and predict its spatial features using a single 48 by 28 by 28 grid fused from one, two, four or eight input lights. Independent lamp angles for evaluation. Test two versus eight views, six extrapolated lights, and hidden or scrambled context across new scenes. No control or metric claims from the pretext objective.",
    )
    save_json(p, spec)
    lock = file_digest(p)
    feats = torch.empty(N, len(PROGRAM), 64, 28, 28, dtype=torch.float16, device="cuda")
    with torch.no_grad():
        for i in range(0, N, 12):
            sl = slice(i, i + 12)
            feats[sl].copy_(enc.features(teacher, ref[sl], frames[sl]))
    print("encoded", fit, round(time.monotonic() - tic, 1), flush=True)
    dirs = enc.directions(PROGRAM).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.012, fused=True)
    curves = []
    stat = 0.0
    schedule = []
    rows = torch.arange(9, device="cuda")[:, None] * PER
    for i in range(1, STEPS + 1):
        count = (1, 2, 4, 8)[(i - 1) % 4]
        sel = (rows + torch.randint(PER, (9, BATCH // 9), device="cuda")).flatten()
        order = torch.rand(BATCH, len(PROGRAM), device="cuda").argsort(1)
        target = order[:, 0]
        ctx = order[:, 1 : count + 1]
        schedule.append(torch.cat((sel[:, None], order), 1).int())
        y = feats[sel, target].float()
        views = feats[sel[:, None], ctx].float()
        rate = min(1.0, i / 120) * (0.045 + 0.955 * math.cos(0.5 * math.pi * i / STEPS) ** 2)
        opt.param_groups[0]["lr"] = rate * 0.001
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(views, dirs[ctx], dirs[target])
        # The denominator is a batch constant. The unlit teacher response
        # is zero. Learn to predict departures from it using other lights.
        err = (pred.float() - y).square().mean()
        energy = y.square().mean()
        loss = err / energy.clamp_min(1.0e-5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        stat = stat + torch.stack([loss.detach(), err.detach(), energy])
        if i % 200 == 0:
            vals = (stat / 200).tolist()
            assert np.isfinite(vals).all()
            curves.append([i, *vals, time.monotonic() - tic])
            print("step", fit, i, np.round(vals, 5), round(curves[-1][-1], 1), flush=True)
            stat = 0.0
    base.core.atomic_save(ckpt, dict(plan=lock, state=net.cpu().state_dict()))
    draw = torch.stack(schedule).cpu().numpy()
    assert (draw[:, :, 1:] != draw[:, :, 1:2]).sum() == STEPS * BATCH * (len(PROGRAM) - 1)
    save_json(
        path / "score.json",
        dict(
            plan=lock,
            sha=file_digest(ckpt),
            peak=torch.cuda.max_memory_allocated(),
            curves=curves,
            draw=hashlib.sha256(draw.tobytes()).hexdigest(),
        ),
    )
    print("saved", fit, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.25)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    t = time.monotonic()
    a, b, spec = dataset()
    print("rendered", N, round(time.monotonic() - t, 1), flush=True)
    for fit in FITS:
        train(fit, a, b, spec)
