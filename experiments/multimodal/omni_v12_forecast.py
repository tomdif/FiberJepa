"""Forecast change using directional information inside the current clip.
One linear combination of residuals is shared across the full training mix.
The encoder and other heads stay frozen. No external state, task label,
split indicator, training statistics by domain or target at inference.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v6

from . import omni_v12_foundation_eval as base
from . import omni_v12_media as media
from .omni_v12_cache import file_digest, save_json

ROOT = base.OUT.parent / "retention"
SOURCES = ["libero_train", "droid_train", "cria_train"]
ORDER = ["hold", "frozen", "velocity", "half", "quarters", "model", "joint", "rewind", "wrong"]


def norm(x):
    return F.layer_norm(x, (x.shape[-1],))


def motions(net, tokens, u, mask):
    def enc(x):
        return norm(net.encode_video(x)[1])

    z = enc(tokens)

    def dynamic(control):
        a, b, _ = net.step_video_twin(z, control, mask, z.new_zeros(len(z), 16), z.new_zeros(len(z), 16))
        return norm(0.5 * (a + b)) - z

    # V-JEPA 2 tokens were pooled in time order. Restrict attention to each
    # half and each quarter of the observed window, using the same encoder.
    left, right = enc(torch.cat(tokens.chunk(2, 1))).chunk(2)
    q0, q1, q2, q3 = enc(torch.cat(tokens.chunk(4, 1))).chunk(4)
    forward = dynamic(u)
    free = dynamic(u * 0)
    odd = (forward - dynamic(-u)) * 0.5
    even = forward - free - odd
    # Each of these vectors transforms like a latent displacement.
    return z, torch.stack([right - left, q3 - q0, q2 - q1, q3 + q0 - q1 - q2, free, odd, even], -1)


def fit(X, y):
    # A single scalar per direction. No domain assignment or intercept.
    a = X.double().reshape(-1, X.shape[-1])
    b = y.double().reshape(-1)
    gram = a.T @ a / len(a)
    rho = 0.002 * torch.diag(gram).mean()
    return torch.linalg.solve(
        gram + rho * torch.eye(len(gram), dtype=a.dtype, device=a.device), a.T @ b / len(a)
    ).float()


def read(k):
    p = media.CACHE / "vjepa2" / (k + ".npz")
    with np.load(p, allow_pickle=False) as f:
        return tuple(
            torch.from_numpy(f[n]).cuda().float() for n in ["v_past", "v_fut", "act_blk", "act_mask"]
        )


def encode(net, v, act, mask):
    result = [
        motions(net, xx, aa, mm)
        for xx, aa, mm in zip(v.split(256), act.split(256), mask.split(256), strict=True)
    ]
    return tuple(torch.cat(z) for z in zip(*result, strict=True))


def collect(net):
    parts = []
    targets = []
    for k in SOURCES:
        tokens, b, u, m = read(k)
        assert len(b) == 4096
        z, x = encode(net, tokens, u, m)
        g = norm(net.encode_video(b)[1])
        parts.append(x)
        targets.append(g - z)
    a = torch.cat(parts)
    y = torch.cat(targets)
    coef = {
        "joint": fit(a, y),
        "model": fit(a[:, :, 4:], y),
        "velocity": fit(a[:, :, 0:1], y),
        "quarters": fit(a[:, :, :4], y),
    }
    return coef


def eval_set(net, k, coef):
    raw, b, u, m = read(k)
    z, x = encode(net, raw, u, m)
    # Reversing the pooled token groups in time keeps spatial order within
    # each group. Its input is identical to the original set of tokens.
    rev = raw.reshape(len(z), 4, 4, -1).flip(1).reshape_as(raw)
    zr, xr = encode(net, rev, u, m)
    _, xs = encode(net, raw, u.roll(len(z) // 2, 0), m)
    p = dict(
        hold=z,
        frozen=norm(z + x[:, :, 4:].sum(2)),
        velocity=norm(z + x[:, :, :1] @ coef["velocity"]),
        half=norm(z + 0.5 * x[:, :, 0]),
        quarters=norm(z + x[:, :, :4] @ coef["quarters"]),
        model=norm(z + x[:, :, 4:] @ coef["model"]),
        joint=norm(z + x @ coef["joint"]),
        rewind=norm(zr + xr @ coef["joint"]),
        wrong=norm(z + xs @ coef["joint"]),
    )
    assert list(p) == ORDER
    g = norm(net.encode_video(b)[1])
    scores = {tag: (y - g).square().mean(-1) for tag, y in p.items()}
    print(
        k,
        "time reversal max",
        float((zr - z).abs().max()),
        {tag: round(float(v.mean()), 6) for tag, v in scores.items()},
        flush=True,
    )
    return dict(delta=float((zr - z).abs().max()), values={tag: x.tolist() for tag, x in scores.items()})


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    base.seed(8719212)
    model = omni_v6.load(base.MODEL, sha256=base.WEIGHT, device="cuda", attach_ssl=False).model
    net = model.omni6.video.eval().requires_grad_(False)
    folder = ROOT / "forecast"
    folder.mkdir(exist_ok=True, parents=True)
    plan = folder / "plan.json"
    coefs = collect(net)
    spec = dict(
        model=base.WEIGHT,
        code=file_digest(Path(__file__)),
        train={k: file_digest(media.CACHE / "vjepa2" / (k + ".npz")) for k in SOURCES},
        count=12288,
        coef={k: w.tolist() for k, w in coefs.items()},
        variants=ORDER,
        primary="joint",
        purpose="One common vector predictor fitted on prior training recordings, with no state, no class labels or test inputs. Fixed comparison versus persistence, original blind prediction, reversed token order and shuffled commands.",
    )
    if plan.exists():
        assert base.read(plan) == spec
    else:
        save_json(plan, spec)
    print("global coefficients", spec["coef"], flush=True)
    for k in media.VI:
        path = folder / (k + ".json")
        if path.exists():
            assert base.read(path)["plan"] == file_digest(plan)
            continue
        r = eval_set(net, k, coefs)
        save_json(
            path, dict(plan=file_digest(plan), source=file_digest(media.CACHE / "vjepa2" / (k + ".npz")), **r)
        )


if __name__ == "__main__":
    run()
