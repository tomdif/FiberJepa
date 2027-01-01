"""Measure within-session transfer. Charge all three warm-up episodes.

The same frozen v10 planner is used for all tasks, goals and controls.
Only the evaluator changes the actuator convention. Session boundaries
are provided. This does not evaluate abrupt changes within a session.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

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

OUT = f.OUT.parent / "comparison/progress_repeat"
START = 64
COUNT = 48
GROUP = 8
KINDS = ["ordinary", "signed", "dense"]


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
    offsets = list(range(START, START + COUNT, GROUP))
    seeds = [18537231 + 79471 * i for i in offsets]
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
        registry={t: file_digest(f.SOURCE / f"{t}.json") for t in f.TASKS},
        source="confirm",
        history="joint",
        history_offsets=[20 + 32 * i for i in range(6)],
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
        criterion="Repeat the responsive control rule, frozen after development on prior sessions. Require at least one observed transition before any correction. For fully reversed bases delay while visual progress continues. For other supported corrections retain the 28-command prefix. Six new session draws for 48 starts at indices 64 to 111 of the existing confirmation registry. Three separately fitted reverse networks. Use the identical forward model and controller and same deployment rule. The first two episodes fit and the third can veto. Each of these three counts for every fit, including short or unsuccessful histories. Capture history once in memory. Use all three seeds per condition, compare both deadlines at episode level. No changes after observing results. Report every image mismatch or loss. Exclude no changed commands without a recorded failure. Open results only once all blocks complete. This is a controlled simulated test on existing registries.",
    )
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for lo, seed in zip(offsets, seeds, strict=True):
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                db = f.Packed(t, "confirm")
                archive = f.Packed(t, "joint")
                assert set(db.fields["episode"]).isdisjoint(archive.fields["episode"])
                pre = matched.probe(env, archive, "rtx")
                tic = time.monotonic()
                for kind in KINDS:
                    b = wiring.transform(db.axes, kind, seed)

                    context = OUT / kind / t / f"session_{lo:03}.json"
                    context.parent.mkdir(exist_ok=True, parents=True)
                    test = motor.Actuator(env, b)
                    if not context.exists():
                        episodes = []
                        samples = []
                        start = 20 + 32 * ((lo - START) // GROUP)
                        for idx in range(start, start + 3):
                            episode, states = record(test, archive, net, ssl, idx)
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
