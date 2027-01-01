"""Short impulses trained entirely on actions and displacements of image moments.

For a free moving tip the response to a command is almost linear. Learn its
finite impulse response on distant pairs. At contact, predict corrections and
the rigid object displacement in the object's initial frame. No simulator at
training time. The visuomotor representation is specific to the PushT camera.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_orbit as orbit
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_orbit import POLAR, STATES, atomic_save, basis, replay, rotate

ROOT = POLAR / "impulse_v1"


def plane(c):
    x, y = c.unbind(-1)
    return torch.stack([x, -y, y, x], -1).view(-1, 2, 2)


def transform(x, r):
    return torch.bmm(x[:, None], r)[:, 0]


class Impulse(nn.Module):
    def __init__(self):
        super().__init__()
        grid = torch.linspace(-18, 18, 9)
        self.register_buffer(
            "centers", torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1).view(1, -1, 2)
        )
        self.register_buffer("coeff", torch.zeros(4))
        self.net = nn.Sequential(
            nn.Linear(81 + 2 + 8 + 2, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )

    def response(self, p, u):
        # Average location over the first half of the displacement.
        drag = (u * self.coeff[None, :, None]).sum(1)
        mid = p + 0.40 * drag
        r2 = (mid[:, None] - self.centers).square().sum(-1)
        radial = (-r2 / 21.0).exp()
        features = torch.cat([p / 18, drag / 7, u.flatten(1) * 4, radial], 1)
        code = self.net(features)
        # A distant tip cannot contact the object during this segment.
        flag = (
            (
                24
                - torch.minimum(
                    torch.linalg.vector_norm(p, dim=-1, keepdim=True),
                    torch.linalg.vector_norm(p + drag, dim=-1, keepdim=True),
                )
            )
            / 4
        ).clamp(0, 1)
        y = code * flag
        return torch.cat([drag + 3 * y[:, :2], 3 * y[:, 2:]], 1)

    def forward(self, z, last, control):
        # z holds visual tip center, body center, cos and sin. No true state.
        r = plane(z[:, 4:6])
        p = transform(z[:, :2] - z[:, 2:4], r)
        u = rotate(torch.cat([last[:, None], control], 1), r)
        y = self.response(p, u)
        pos = z[:, :4] + rotate(y[:, :4].view(-1, 2, 2), r.transpose(1, 2)).flatten(1)
        yaw = y[:, 4] / 12
        axis = transform(torch.stack([yaw.cos(), yaw.sin()], 1), r.transpose(1, 2))
        return torch.cat([pos, axis], 1)


def relative(data, idx):
    z, u, _, _ = data
    x = z[idx]
    f = z[idx + 3]
    r = basis(x)
    p = transform(x[:, :2] - x[:, 2:4], r)
    a = rotate(u[idx[:, None] + torch.arange(-1, 3, device=u.device)], r)
    d = rotate(torch.stack([f[:, :2] - x[:, :2], f[:, 2:4] - x[:, 2:4], f[:, 4:6]], 1), r)
    t = torch.atan2(d[:, 2, 1], d[:, 2, 0]) * 12
    return p, a, torch.cat([d[:, :2].flatten(1), t[:, None]], 1)


def fit(a):
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    data = replay("cuda", STATES)
    p, u, y = relative(data, data[2])
    # Remove unreliable harmonics in the training frames only.
    ok = (y[:, :2].norm(dim=1) < 23) & (y[:, 2:].norm(dim=1) < 12)
    far = (p.norm(dim=1) > 24) & ((p + y[:, :2]).norm(dim=1) > 24) & ok
    A = u[far].transpose(1, 2).reshape(-1, 4).double()
    b = y[far, :2].reshape(-1, 1).double()
    m = Impulse().cuda()
    m.coeff.copy_(torch.linalg.solve(A.T @ A, A.T @ b).flatten().float())
    idx = ok.nonzero().flatten()
    hits = (ok & (y[:, 2:].norm(dim=1) > 0.85)).nonzero().flatten()
    out = ROOT / f"fit_{a.seed}"
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        seed=a.seed,
        batch=a.batch,
        steps=a.steps,
        initial=file_digest(STATES),
        source=file_digest(Path(__file__)),
        geometry=file_digest(Path(orbit.__file__)),
        params=sum(p.numel() for p in m.parameters()),
        usable=len(idx),
        movers=len(hits),
        coeff=m.coeff.tolist(),
    )
    cfg = out / "spec.json"
    if cfg.exists():
        assert read(cfg) == spec
    else:
        save_json(cfg, spec)
    if (out / "receipt.json").exists():
        assert read(out / "receipt.json")["model"] == file_digest(out / "model.pt")
        return
    print(spec, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.008, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 0.00008)
    for i in range(a.steps):
        sel = torch.cat([ids[torch.randint(len(ids), (a.batch // 2,), device="cuda")] for ids in (idx, hits)])
        r = m.response(p[sel], u[sel])
        loss = F.smooth_l1_loss(r, y[sel], beta=0.18, reduction="none")
        total = 0.35 * loss[:, :2].mean() + loss[:, 2:].mean()
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
        sched.step()
        if (i + 1) % 1000 == 0:
            print(i + 1, (r - y[sel]).abs().mean(0).tolist(), flush=True)
    atomic_save(out / "model.pt", dict(state=m.state_dict(), spec=spec))
    save_json(out / "receipt.json", dict(model=file_digest(out / "model.pt"), config=file_digest(cfg)))


def load_fit(seed):
    root = ROOT / f"fit_{seed}"
    receipt = read(root / "receipt.json")
    assert receipt["model"] == file_digest(root / "model.pt") and receipt["config"] == file_digest(
        root / "spec.json"
    )
    model = Impulse()
    obj = torch.load(root / "model.pt", weights_only=True, map_location="cpu")
    assert obj["spec"] == read(root / "spec.json") and obj["spec"]["source"] == file_digest(Path(__file__))
    model.load_state_dict(obj["state"])
    return model.eval(), receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--batch", type=int, default=1536)
    fit(p.parse_args())
