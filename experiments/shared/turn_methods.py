"""One controller per camera interval, independent of task and test stratum."""

from __future__ import annotations

from dataclasses import asdict, replace

import torch

from fiber.interval import Ten
from fiber.placement import TRIALS, install
from fiber.spans import OPTIONS

from .challenge import expected_peer
from .spans_report import expected
from .ticks import FinalLook, calls
from .transcript import check
from .transfer_methods import agent, weights

FIVE = ("shared", "geometric", "short", "unified", "wide")
TEN = ("rolling", "late", "retained", "both")
EXTRA = ("rolling_final", "late_final", "both_final")
E5 = ("e5", "e5_ten", "e5_direct")
METHODS = (*FIVE, *TEN, *EXTRA, *E5)
PUBLIC = ("unified", "wide", "rolling", "late", "both", *EXTRA)
CLOCK = (5, 4, 3, 2, 1) * 3 + (5, 4, 3)


class Direct:
    """Run an intact E5 actor with explicit, fixed horizon and feedback schedules."""

    def __init__(self, actor, method):
        self.actor = actor
        self.step, self.stages = e5_clock(method)
        self.meta = dict(actor.meta, commit=self.step, horizons=list(self.stages))

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        turns = {0 if i is None else i for i in memory}
        check(len(turns) == 1, "Asynchronous batch")
        t = turns.pop()
        check((t > 0) == obs.replan and t < len(self.stages), "Schedule")
        n = self.stages[t]
        a = self.actor
        h = (torch.as_tensor(obs.history, device=a.device) - a.mu) / a.sd
        info = dict(
            pixels=a.pixels(obs.current), goal=a.pixels(obs.goal), action=h.reshape(len(h), 1, -1)
        )
        u = a.model.get_action(info, horizon=n)
        commands = (u.reshape(len(h), n * 5, -1) * a.sd + a.mu).cpu().numpy()
        return commands, [t + 1] * len(h)


def e5_clock(k):
    if k == "e5":
        return 5, CLOCK
    if k == "e5_ten":
        return 10, OPTIONS["late"].stages
    check(k == "e5_direct", "Unknown E5 clock")
    return 25, (5,) * 4


def make(k, s, device, limit=90):
    check(k in METHODS, "Policy")
    if k in E5:
        from .practice import peer

        return Direct(peer(s, device), k)
    if k in FIVE:
        return install(agent("unified", s, device), "wide") if k == "wide" else agent(k, s, device)
    name = k.removesuffix("_final")
    spec = OPTIONS["rolling" if name == "rolling" else "late"]
    if name == "retained":
        spec = replace(spec, predict=False)
    who = Ten(weights("unified", s), device, spec)
    if name == "both":
        install(who, "wide")
    return FinalLook(who, limit) if k in EXTRA else who


def metadata(data, k, s, limit=90):
    check(k in METHODS, "Unknown controller")
    if k in E5:
        step, stages = e5_clock(k)
        return dict(expected_peer(s), commit=step, horizons=list(stages))
    if k in FIVE:
        who = data["policies"][str(s)]["unified" if k == "wide" else k].copy()
    else:
        choice = "rolling" if k.startswith("rolling") else "late"
        who = expected(data, "", "", s, choice, OPTIONS[choice])["policy"]
        if k == "retained":
            who["midpoint"] = "previous"
        if k in EXTRA:
            who.update(commit=5, decisions_after=calls(limit))
    if k in ("wide", "both", "both_final"):
        who.update(placement=asdict(TRIALS["wide"]))
    return who
