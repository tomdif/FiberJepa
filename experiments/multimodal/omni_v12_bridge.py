"""A two-ended latent bridge trained on the same replay as the frozen controller.

Train a shared, direction-conditioned map from two images to a visual state six
actions in from either end of that trajectory. A short trajectory has coincident
intermediate and endpoint states. The reverse input is the current image and
goal, never the unknown future commands. The forward input additionally sees
only the actions already executed. Compare forward-only, backward staging and a
mixture at the same action budget. No contact annotations or simulator inputs.
"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA, atomic_save, mlp
from .omni_v12_evaluate import VisualAgent, evaluate, parser


def steps(start, gap, k):
    hop = gap.clamp_max(k)
    return torch.stack((start, start + hop, start + gap - hop, start + gap), 1)


class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.advance = mlp(3 * 256 + 6 + 1, 256, 512)

    def forward(self, start, end, history, sign):
        features = torch.cat([start, end, end - start, history.flatten(1) * 3, sign * 6], dim=-1)
        return F.layer_norm(start + self.advance(features).float(), (256,))


def sample(offsets, lengths, n, device):
    epi = torch.randint(len(lengths), (n,), device=device)
    gap = torch.randint(1, 36, (n,), device=device)
    gap[torch.rand(n, device=device) < 0.3] = 25
    # Require every selected frame and every preceding command in this episode.
    t = (torch.rand(n, device=device) * (lengths[epi] - gap - 3)).long() + 3
    start = offsets[epi] + t
    return steps(start, gap, 6), gap


def fit(a):
    p = a.bridge
    p.parent.mkdir(parents=True, exist_ok=True)
    guard = p.with_suffix(".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    index = json.loads(a.index.read_text())
    meta = json.loads((a.latents / "done.json").read_text())
    if (
        index["task"] != "pusht"
        or not meta["index"] == ck["meta"]["index_sha256"] == file_digest(a.index)
        or meta["model"] != file_digest(a.model)
    ):
        raise ValueError("Mismatched model and latents")
    if file_digest(a.latents / "codes.npy") != meta["codes"] or meta["split"] != "train":
        raise RuntimeError("Stale latent cache")
    if json.loads((a.cache / "progress.json").read_text()) != {
        "processed": len(index["splits"]["train"]),
        "split": meta["index"],
    }:
        raise ValueError("Wrong actions")
    spec = dict(
        model=meta["model"],
        index=meta["index"],
        source=file_digest(Path(__file__)),
        steps=a.fit_steps,
        seed=a.fit_seed,
        batch=256,
        codes=meta["codes"],
    )
    if p.exists():
        if torch.load(p, weights_only=True, map_location="cpu")["spec"] != spec:
            raise ValueError("Changed bridge")
        return
    dev = torch.device("cuda")
    torch.manual_seed(a.fit_seed)
    torch.cuda.set_per_process_memory_fraction(0.05)
    lengths = torch.tensor(index["lengths"], device=dev)
    if min(index["lengths"]) <= 38:
        raise ValueError("Replay too short")
    offsets = lengths.cumsum(0) - lengths
    z = torch.from_numpy(np.load(a.latents / "codes.npy", allow_pickle=False)).to(dev)
    cmd = torch.from_numpy(np.load(a.cache / "actions.npy", allow_pickle=False)).to(dev)
    frozen = DirectJEPA(**ck["cfg"])
    frozen.load_state_dict(ck["state"])
    frozen.eval().requires_grad_(False).to(dev)
    model = Bridge().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.fit_steps, eta_min=0.00003)
    past = torch.arange(-3, 0, device=dev)
    forward = torch.arange(6, device=dev)
    n = spec["batch"]
    sign = torch.cat([torch.ones(n, 1, device=dev), -torch.ones(n, 1, device=dev)])
    for step in range(1, a.fit_steps + 1):
        ids, gap = sample(offsets, lengths, n, dev)
        x, near, back, g = z[ids].unbind(1)
        h = cmd[ids[:, 0, None] + past]
        h[torch.rand(n, device=dev) < 0.5] = 0
        target = torch.cat([near, back])
        y = cmd[ids[:, 0, None] + torch.minimum(forward[None], gap[:, None] - 1)]
        y = torch.where(forward[None, :, None] < gap[:, None, None], y, 0)
        start = torch.cat([x, g])
        end = torch.cat([g, x])
        histories = torch.cat([h, torch.zeros_like(h)])
        estimated = model(start, end, histories, sign)
        appearance = F.smooth_l1_loss(estimated, target, beta=0.20)
        # The very same frozen inverse must produce a useful incoming path
        # when given the estimated forward waypoint instead of its true image.
        pred = frozen.commands(x, estimated[:n], h)
        inverse = F.smooth_l1_loss(pred, y, beta=0.10)
        loss = appearance + 0.7 * inverse
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            proxy = (estimated - target).norm(dim=1).mean() / (start - target).norm(dim=1).mean()
            print("bridge", step, float(loss.detach()), float(proxy.detach()), flush=True)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite bridge")
    specfile = p.with_suffix(".json")
    atomic_save(p, dict(state=model.state_dict(), spec=spec))
    save_json(
        specfile, dict(sha=file_digest(p), spec=spec, parameters=sum(x.numel() for x in model.parameters()))
    )


def factory(weights, variant):
    class Waypoint(VisualAgent):
        def __init__(self, *args):
            super().__init__(*args)
            self.bridge = Bridge().eval()
            self.bridge.load_state_dict(weights)
            self.bridge.to(self.device)

        @torch.inference_mode()
        def decide(self, rgb):
            x = self.encode(rgb)
            g = self.goal
            h = torch.from_numpy(self.prev)[None].to(self.device)
            signs = torch.tensor([[1.0], [-1.0]], device=self.device)
            pair = self.bridge(torch.cat([x, g]), torch.cat([g, x]), torch.cat([h, 0 * h]), signs)
            direct, via, stage = self.model.commands(
                x.expand(3, -1), torch.cat([g, pair]), h.expand(3, -1, -1)
            )
            if variant == "forward":
                plan = via
            elif variant == "backward":
                # If the predicted predecessor is already at hand, finish.
                left = (pair[1] - x[0]).norm()
                total = (g - x).norm().clamp_min(1e-5)
                gate = (left / total).clamp(0, 1)
                plan = gate * stage + (1 - gate) * direct
            elif variant == "joint":
                # Downweight intermediate commands that disagree with each
                # other. Keep direct control where the bridge is ambiguous.
                discrepancy = (via - stage).norm()
                blend = 0.65 * torch.exp(-discrepancy)
                plan = direct * (1 - blend) + blend * 0.5 * (via + stage)
            else:
                raise ValueError(variant)
            actions = plan[: self.commit].clamp(-1, 1).cpu().numpy()
            if not np.isfinite(actions).all():
                raise RuntimeError("Nonfinite command")
            self.prev = np.concatenate([self.prev, actions])[-self.model.history :]
            return actions

    Waypoint.__name__ = "Bridge_" + variant
    return Waypoint


if __name__ == "__main__":
    p = parser()
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--fit-seed", type=int, default=0)
    p.add_argument("--fit-steps", type=int, default=5000)
    p.add_argument("--latents", type=Path, default=Path("scratch/v12_pusht_latent"))
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_pusht"))
    p.add_argument("--variant", choices=["forward", "backward", "joint", "fit"], required=True)
    a = p.parse_args()
    if a.split != "dev" or a.gain != 1 or a.blend != 0:
        p.error("Use only the development panel and default gain")
    if a.variant == "fit":
        fit(a)
    else:
        extra = torch.load(a.bridge, map_location="cpu", weights_only=True)
        if extra["spec"]["model"] != file_digest(a.model) or extra["spec"]["source"] != file_digest(
            Path(__file__)
        ):
            raise RuntimeError("Stale bridge")
        a.out.mkdir(exist_ok=True, parents=True)
        fp = a.out / "controller.json"
        ctrl = dict(bridge=file_digest(a.bridge), variant=a.variant)
        if fp.exists() and json.loads(fp.read_text()) != ctrl:
            raise ValueError("Wrong policy")
        save_json(fp, ctrl)
        evaluate(a, agent_factory=factory(extra["state"], a.variant))
