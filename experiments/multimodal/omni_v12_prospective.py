"""Prospective validation of the frozen progress rule on untouched starts.

All protocol differences below apply only to the observation archive and
the evaluator's hidden actuator transform. The planner is unchanged.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import data, evaluate

from . import omni_v12_advance as development
from . import omni_v12_alignment_control as motor
from . import omni_v12_alignment_eval as wiring
from . import omni_v12_consistency as policy
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_late as delayed
from . import omni_v12_matched as matched
from . import omni_v12_meet as method
from . import omni_v12_predecessor_fit as fit
from . import omni_v12_reciprocal as change
from . import omni_v12_recourse_eval as get
from . import omni_v12_responsive as progress
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/prospective"
GROUP = 6
KINDS = ["ordinary", "signed", "dense", "inverted", "scaled"]
REG = f.SOURCE.parent / "untouched"


class Cases:
    def __init__(self, t):
        spec = f.read(REG / (t + ".json"))
        file = f.BASE / f"scratch/v12_untouched/{t}.npz"
        assert spec["archive"] == file_digest(Path(data.__file__)) and spec["n"] == 27
        assert spec["sha"] == file_digest(file)
        assert spec["parent"] == file_digest(f.SOURCE.parent / "fresh" / (t + ".json"))
        with np.load(file, allow_pickle=False) as db:
            self.fields = {k: db[k] for k in db.files}
        for k in ("row", "episode", "start"):
            assert self.fields[k].tolist() == spec[k]
        self.task = t
        self.axes = int(self.fields["axes"])
        self.images = self.fields["rgb"]
        assert self.images.shape == (54, 224, 224, 3)

    def select(self, i, setting):
        assert setting in ("standard", "cross") and 0 <= i < 27
        head = i // 9 * 9 + 3
        j = i if setting == "standard" else head + (i - head + 2) % 6
        return j, self.images[i : i + 1].copy(), self.images[27 + j : 28 + j].copy()

    def configure(self, env, i, j):
        self._f = {
            k: {0: value[i], 25: value[j + 27]}
            for k, value in self.fields.items()
            if k not in ("rgb", "axes", "row", "episode", "start")
        }
        data.Archive.configure(self, env, 0, 25, 920103 + i)


def hidden(d, name, seed):
    if name == "inverted":
        return -np.eye(d)
    if name == "scaled":
        return wiring.transform(d, "dense", seed + 739) * np.linspace(0.5, 1.0, d)
    return wiring.transform(d, name, seed)


def record(env, db, net, ssl, i):
    j, x, g = db.select(i, "standard")
    key = f.sha(np.concatenate([x, g]))
    assert not fork.execute(env, db, i, j, [])
    agent = policy.Record(net, ssl)
    tape = []
    ms = []
    images = []
    while len(tape) < 50:
        if tape:
            x = env.render()[None]
        images.append(f.sha(x))
        hit, dt = fork.block(env, agent, db, i, x, g, tape)
        ms.append(dt)
        if hit:
            break
    first = len(tape) if hit else 0
    replay = fork.execute(env, db, i, j, tape)
    assert first == replay and len(agent.history) == len(ms) - 1
    return dict(
        pair=key, i=i, j=j, actions=tape, first=first, replay=replay, ms=ms, pictures=images
    ), agent.history


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.21)
    f.seed(8435)
    net, ssl = get.load()
    path = OUT / "plan.json"
    source = fit.OUT / "plan.json"
    models = {}
    frozen = {}
    for k in fit.SEEDS:
        ck = fit.ROOT / f"seed_{k}.pt"
        assert file_digest(ck) == f.read(fit.OUT / f"seed_{k}.json")["sha"]
        models[str(k)] = method.install(net.world, ck, file_digest(source), k)
        frozen[str(k)] = file_digest(ck)
    OUT.mkdir(parents=True, exist_ok=True)
    offsets = [3, 12, 21]
    seeds = [35884367 + 1229 * i for i in offsets]
    spec = dict(
        model=get.WEIGHT,
        training=file_digest(source),
        frozen=frozen,
        steps=change.NITER,
        threshold=change.CUTOFF,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                responsive=progress,
                advance=development,
                reciprocal=change,
                predecessor=change.reverse,
                meet=method,
                predecessor_fit=fit,
                late=delayed,
                alignment_control=motor,
                alignment_eval=wiring,
                consistency=policy,
                passive=policy.model,
                alignment=policy.basis,
                recourse=policy.model.search,
                recourse_eval=get,
                foundation_eval=f,
                continuation_eval=fork,
                matched=matched,
            ).items()
        },
        tasks=f.TASKS,
        registry={t: file_digest(REG / f"{t}.json") for t in f.TASKS},
        source="untouched",
        history="untouched",
        history_offsets=[0, 9, 18],
        warmup=3,
        offsets=offsets,
        seeds=seeds,
        group=GROUP,
        conditions=KINDS,
        settings=["standard", "cross"],
        budget=50,
        commit=4,
        planner="open",
        cut=delayed.CUT,
        criterion="Prospective test of the identical progress rule on remaining previously unused episodes. Three sessions of nine in each environment. No results before every block is complete. All three warmup goals charged. The fixed planner receives only RGB, issued commands and actuator count. Protocol testing includes an intentional full reversal and a nonorthogonal hidden action map with 0.5 to 1 gains in addition to the original classes. All transforms reuse starts. Use seeds offset by the index of each archive to avoid copying a random mapping across domains. No promotion with regression at 25 or 50 on any fit. Any image failure remains unresolved. This is an internal test, not a public score.",
    )
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for lo, draw in zip(offsets, seeds, strict=True):
        for ti, t in enumerate(f.TASKS):
            seed = draw + 1063 * ti
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                db = Cases(t)
                archive = f.Packed(t, "joint")
                assert set(db.fields["episode"]).isdisjoint(archive.fields["episode"])
                pre = matched.probe(env, archive, "rtx")
                tic = time.monotonic()
                for kind in KINDS:
                    b = hidden(db.axes, kind, seed)

                    context = OUT / kind / t / f"session_{lo:03}.json"
                    context.parent.mkdir(exist_ok=True, parents=True)
                    test = motor.Actuator(env, b)
                    if not context.exists():
                        episodes = []
                        samples = []
                        start = lo - 3
                        for idx in range(start, start + 3):
                            episode, states = record(test, db, net, ssl, idx)
                            episodes.append(episode)
                            samples.append(states)
                        estimates = {}
                        for tag, back in models.items():
                            before = time.monotonic()
                            estimate, info = change.infer(net.world, back, samples, db.axes)
                            estimates[tag] = dict(
                                log=info,
                                matrix=estimate.tolist(),
                                start=development.onset(estimate),
                                seconds=time.monotonic() - before,
                            )
                        save_json(
                            context,
                            dict(
                                plan=lock,
                                task=t,
                                kind=kind,
                                seed=seed,
                                environment=b.tolist(),
                                episodes=episodes,
                                estimates=estimates,
                            ),
                        )
                        del samples
                    ctx = f.read(context)
                    assert ctx["plan"] == lock and ctx["seed"] == seed and ctx["environment"] == b.tolist()
                    assert list(ctx["estimates"]) == list(frozen)
                    print(t, lo, kind, "history complete", flush=True)
                    for i in range(lo, lo + GROUP):
                        setting = spec["settings"][(i - lo) % 2]
                        out = OUT / kind / t / f"case_{i:03}.json"
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        base = motor.control(test, db, net, ssl, np.eye(db.axes), i, setting)
                        result = {}
                        for tag, est in ctx["estimates"].items():
                            if not est["log"]["pick"]:
                                continue
                            if est["start"] == 0:
                                if not 0 < base["first"] <= 4:
                                    value = progress.control(test, db, net, ssl, est["matrix"], i, setting)
                                    n = value["switch"] or len(value["actions"])
                                    if (
                                        value["actions"][:n] != base["actions"][:n]
                                        or value["pictures"][: 1 + n // 4] != base["pictures"][: 1 + n // 4]
                                    ):
                                        value["prefix_drift"] = True
                                    result[tag] = value
                            elif not 0 < base["first"] <= delayed.CUT:
                                result[tag] = delayed.resume(
                                    test, db, net, ssl, est["matrix"], i, setting, base
                                )
                        save_json(
                            out,
                            dict(
                                plan=lock,
                                context=file_digest(context),
                                task=t,
                                kind=kind,
                                offset=lo,
                                setting=setting,
                                base=base,
                                adapt=result,
                            ),
                        )
                    print(t, lo, kind, "complete", round(time.monotonic() - tic, 1), flush=True)
                post = matched.probe(env, archive, "rtx")
                save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
