"""Can inconsistent image conventions still yield the correct commands?

No simulated pose, ground truth orientation or hidden mapping reaches the actor.
Calibration uses other episodes. Same frozen action ranking across all conditions.
"""

import time
from pathlib import Path

import cv2
import torch

from fiber import evaluate

from . import omni_v12_alignment_control as motor
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_orientation as algorithm
from . import omni_v12_orientation_eval as fit
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/orientation_packed"
START = 224
GROUP = 2
CASES = ["ordinary", "display", "signed", "combined"]


def orient(x, idx):
    return algorithm.transform(torch.from_numpy(x.copy(order="C")), idx).numpy()


class Feed:
    def __init__(self, db, env, hardware, correction, wiring):
        self.db = db
        self.env = motor.Actuator(env, wiring)
        self.hardware = hardware
        self.correction = correction
        self.axes = db.axes

    def adapt(self, x):
        y = orient(x, self.hardware)
        return orient(y, self.correction)

    def select(self, i, setting):
        j, x, g = self.db.select(i, setting)
        return j, self.adapt(x), self.adapt(g)

    def configure(self, env, i, j):
        assert env is self
        self.db.configure(self.env, i, j)

    def render(self):
        return self.adapt(self.env.render()[None])[0]

    def step(self, u):
        return self.env.step(u)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.21)
    f.seed(8435)
    net, ssl = get.load()
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    cfg = fit.BASE / "plan.json"
    setup = f.read(cfg)
    assert setup["code"] == file_digest(Path(fit.__file__)) and setup["actor"] == file_digest(
        Path(algorithm.__file__)
    )
    assert setup["model"] == get.WEIGHT
    spec = dict(
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        tasks=f.TASKS,
        calibration=file_digest(cfg),
        registry=setup["registry"],
        start=START,
        group=GROUP,
        offsets=setup["offsets"],
        conditions=CASES,
        settings=["standard", "cross"],
        controls=["uncorrected", "motor", "joint"],
        budget=50,
        commit=4,
        planner="open",
        sources={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                orientation_eval=fit,
                orientation=algorithm,
                alignment_control=motor,
                foundation_eval=f,
                recourse_eval=get,
                matched=matched,
            ).items()
        },
        criterion="Development only. Fixed joint estimator vs uncorrected and motor-only controls. Keep every observed success at both budgets in every environment, including natural images and actions. Silent mapping aliases share rollouts. One transformation per group. Check replay and audit mapping cost.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for j, offset in enumerate(setup["offsets"]):
        lo = START + j * GROUP
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            context = fit.BASE / t
            assert f.read(context / "guard.json")["plan"] == file_digest(cfg)
            env = evaluate.make_env(t)
            try:
                db = f.Packed(t, "confirm")
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                assert set(db.fields["episode"]).isdisjoint(archive.fields["episode"])
                tic = time.monotonic()
                for kind in CASES:
                    ctrl = "signed" if kind in ("signed", "combined") else "ordinary"
                    src = context / f"{ctrl}_{offset}.json"
                    ck = f.read(src)
                    assert ck["plan"] == spec["calibration"] and ck["axes"] == db.axes
                    raw = ck["display"] if kind in ("display", "combined") else 0
                    sol = ck["results"][str(raw)]
                    options = dict(
                        uncorrected=(0, torch.eye(db.axes).tolist()), motor=(0, sol["estimates"][0]["map"])
                    )
                    code = sol["pick"]["joint"]
                    options["joint"] = (code, sol["estimates"][code]["map"])
                    for i in range(lo, lo + GROUP):
                        for setting in spec["settings"]:
                            out = OUT / kind / setting / t / f"case_{i:03}.json"
                            out.parent.mkdir(exist_ok=True, parents=True)
                            if out.exists():
                                assert f.read(out)["plan"] == lock
                                continue
                            rows = {}
                            links = {}
                            for name, (correction, mat) in options.items():
                                same = next((key for key in rows if options[key] == (correction, mat)), None)
                                if same is not None:
                                    links[name] = same
                                    continue
                                view = Feed(db, env, raw, correction, ck["environment"])
                                rows[name] = motor.control(view, view, net, ssl, mat, i, setting)
                            save_json(
                                out,
                                dict(
                                    plan=lock,
                                    context=file_digest(src),
                                    task=t,
                                    offset=offset,
                                    kind=kind,
                                    setting=setting,
                                    hardware=raw,
                                    options=options,
                                    shared=links,
                                    results=rows,
                                ),
                            )
                    print(t, lo, kind, raw, code, round(time.monotonic() - tic, 1), flush=True)
                post = matched.probe(env, archive, "rtx")
                save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
