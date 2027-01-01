"""Which first step retains its benefits if the rest of the plan is interrupted?

Keep all original control decisions through 28 commands. For later decisions,
offer each elite three possible continuations to the same frozen world model.
Rank its goal distance if it completes the plan, coasts, or retraces its
first four commands. Only change a near-tied nominal winner. There are no
labels for contact, geometry, task, episode length or scene.
"""

from __future__ import annotations

import torch

from .omni_v12_foundation_actor import ACT_C, OmniTransfer

MODES = ["reference", "late", "persist", "combined"]
PREFIX = 28


def branches(elites):
    assert elites.ndim == 4 and elites.shape[1] >= 2
    coast = torch.zeros_like(elites)
    coast[:, 0] = elites[:, 0]
    retreat = coast.clone()
    retreat[:, 1] = -elites[:, 0].flip(1)
    return torch.stack([elites, coast, retreat], 0)


def rerank(errors, incumbent):
    # Goal error is [branch, candidate, time]. A favorable transient
    # alone is insufficient to guarantee a low-intervention continuation.
    assert errors.ndim == 3 and errors.shape[0] == 3 and errors.shape[-1] >= 2
    m = errors.amin(2) + 0.12 * errors[:, :, -1] + 0.08 * errors.mean(2)
    ordinary = m[0]
    robustness = 0.60 * m[1] + 0.40 * m[2]
    valid = (ordinary <= 1.012 * ordinary[incumbent]) & (robustness < 0.97 * robustness[incumbent])
    score = (ordinary + 0.55 * robustness).masked_fill(~valid, torch.inf)
    return torch.where(valid.any(), score.argmin(), incumbent), ordinary, robustness


class Continuation(OmniTransfer):
    def __init__(self, model, variant, **cfg):
        assert variant in MODES
        super().__init__(model, variant="reference", **cfg)
        self.method_name = variant
        self.events = []

    @torch.inference_mode()
    def plan(self, current, goal, axes):
        assert len(goal) == len(current) == 1
        sig = goal[0, ::16, ::16, :].tobytes()
        before = self._ep_cache.get(sig)
        n = before["step_count"] if before else 0
        if n < PREFIX:
            assert self.variant == "reference"
            return super().plan(current, goal, axes)
        self.variant = "cycles" if self.method_name in ["late", "combined"] else "reference"
        prev = before["p_prev"]
        issued = super().plan(current, goal, axes)
        s = self._ep_cache[sig]
        bank = s["prev_elites"]
        p = s["p_prev"]
        g = s["pg"]
        paths = branches(bank)
        seq = paths.flatten(0, 1)
        mask = torch.zeros(len(seq), ACT_C, device=p.device)
        mask[:, :axes] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=p.device.type == "cuda"):
            preds = self.omni5.world.rollout_twin(
                p.expand(len(seq), -1, -1), (p - prev).expand(len(seq), -1, -1), seq, mask
            )[0]
        preds = preds.float() + 0.25 * s["res_ema"]
        err = (p - g).square().mean(-1)
        weights = 0.20 + 0.8 * err / err.mean().clamp_min(1.0e-5)
        costs = ((preds - g).square().mean(-1) * weights).mean(-1).reshape(*paths.shape[:3])
        old = (bank[:, 0] - s["prev_act"]).square().sum((1, 2)).argmin()
        new, base, robust = rerank(costs, old)
        change = bool(new != old) and self.method_name in ["persist", "combined"]
        self.events.append(
            dict(
                at=n,
                k=len(bank),
                h=bank.shape[1],
                old=int(old),
                new=int(new),
                changed=change,
                nominal=base[torch.stack([old, new])].tolist(),
                robust=robust[torch.stack([old, new])].tolist(),
            )
        )
        if not change:
            return issued
        s["prev_act"] = bank[new, 0].clone()
        s["prev_pred1"] = preds[new, 0].clone()
        return s["prev_act"][None, :, :axes].cpu().numpy()
