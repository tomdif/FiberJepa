"""Counterfactual motion tests for the frozen single-pass actor.

After the 28-command prefix compare short pulses, accelerations and braking
against the original action. Estimate immediately controllable components by
symmetric signed interventions in command space, inside the prediction model.
Use the model's twin outputs to require supporting evidence from both.
"""

import torch

from . import omni_v6_eval_and_unify as release

MODES = ["direct", "nominal", "split", "shuffled"]
PREFIX = 28


def propose(a, last, mask):
    assert a.shape == (8, 4, 8) and last.shape == (4, 8) and mask.shape == (8,)
    # All inputs use the signed actuator range. Keep padded channels masked.
    first = a[0]
    u = a.flatten(0, 1)
    coast = first * 0
    stop = first.clone()
    stop[2:] = 0.0
    leave = stop.clone()
    leave[2:] = -first[:2].flip(0)
    options = torch.stack(
        [
            first,
            first * 0.50,
            first * 1.65,
            stop,
            leave,
            coast,
            -0.7 * last.flip(0),
            u[::2][:4] * 1.5,
            u[::3][:4] * 2,
            a[1],
            a[2],
            0.7 * first - 0.6 * last,
        ]
    )
    basis = 0.45 * torch.eye(8, device=a.device, dtype=a.dtype)[:, None].expand(-1, 4, -1)
    bank = torch.cat([options, basis, -basis], 0).clamp(-1, 1) * mask
    # Retain a continuation for the direct action and every alternative.
    n = len(bank)
    tails = torch.stack([a[1].expand(n, -1, -1), torch.zeros_like(bank), -bank.flip(1)], 0)
    return torch.stack([bank[None].expand(3, -1, -1, -1), tails * mask], dim=2)


def mobility(pred):
    # Counterfactual variation at each patch of the first predicted image.
    # The final 16 trajectories apply signed individual-axis commands.
    d = pred[0, -16:-8, 0] - pred[0, -8:, 0]
    energy = d.square().mean((0, 2))
    return energy / (energy + energy.mean().clamp_min(1e-6))


def scores(pred, z, g, mobile):
    before = (z - g).square().mean(-1)
    w = 0.2 + 0.8 * before / before.mean().clamp_min(1e-5)
    error = (pred - g).square().mean(-1)
    near = (error[0, :, 0] * w).mean(-1)
    far = (error[0, :, 1] * w).mean(-1)
    # A durable effect on less mobile patches survives a stop or withdrawal.
    fixed = w * (1.0 - 0.85 * mobile)
    fixed = fixed / fixed.mean().clamp_min(1.0e-6)
    durable = (error[1:, :, 1] * fixed).mean(-1).mean(0)
    return 0.5 * near + 0.5 * far, 0.3 * near + 0.25 * far + 0.45 * durable


def select(twins, z, g, kind):
    a, b = twins
    mobile = mobility((a + b) * 0.5)
    if kind == "shuffled":
        mobile = mobile.roll(len(mobile) // 2)
    primary, aware = zip(*(scores(v, z, g, mobile) for v in twins))
    normal = torch.stack(primary)
    value = normal if kind == "nominal" else torch.stack(aware)
    permitted = ((value < 0.98 * value[:, :1]) & (normal <= 1.02 * normal[:, :1])).all(0)
    cost = value.mean(0)
    idx = torch.where(permitted.any(), cost.masked_fill(~permitted, torch.inf).argmin(), 0)
    return idx, normal, value


class Reactive:
    def __init__(self, model, kind):
        assert kind in MODES
        self.actor = release.OmniPlannerV6(model, method="v6_sys1_direct")
        self.kind = kind
        self.events = []

    @torch.inference_mode()
    def plan(self, current, goal, axes):
        assert len(current) == len(goal) == 1
        key = goal[0, ::16, ::16, :].tobytes()
        state = self.actor._ep_cache.get(key)
        if self.kind == "direct" or state is None or state["step_count"] < PREFIX:
            return self.actor.plan(current, goal, axes)
        prev = state["p_prev"]
        last = state["prev_act"]
        at = state["step_count"]
        raw = []

        def remember(module, input, output):
            raw.append(output[0][0].float())

        hook = self.actor.omni6.sys1.register_forward_hook(remember)
        try:
            out = self.actor.plan(current, goal, axes)
        finally:
            hook.remove()
        assert len(raw) == 1
        p = state["p_prev"]
        g = state["pg"]
        mask = p.new_zeros(8)
        mask[:axes] = 1.0
        bank = propose(raw[0], last, mask)
        cmd = bank.flatten(0, 1)
        n = len(cmd)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=p.device.type == "cuda"):
            _, a, b = self.actor.omni5.world.rollout_twin(
                p.expand(n, -1, -1), (p - prev).expand(n, -1, -1), cmd, mask.expand(n, -1)
            )
        twins = [v.float().reshape(*bank.shape[:3], *p.shape) for v in (a, b)]
        idx, base, score = select(twins, p, g, self.kind)
        ix = int(idx)
        self.events.append(
            dict(step=at, choice=ix, normal=base[:, [0, ix]].tolist(), score=score[:, [0, ix]].tolist())
        )
        if ix == 0:
            return out
        state["prev_act"] = bank[0, ix, 0].clone()
        return state["prev_act"][None, :, :axes].cpu().numpy()
