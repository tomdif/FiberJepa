"""Compare goal-conditioned prediction, direct imitation and the previous shared model."""

import argparse
import base64
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_coherence as visual
from . import omni_v12_continuation_eval as fork
from . import omni_v12_control as core
from . import omni_v12_deadline_check as bench
from . import omni_v12_foundation_eval as f
from . import omni_v12_history_eval as sense
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_path_cadence as cadence
from . import omni_v12_path_repair as policy
from . import omni_v12_path_test as prior
from . import omni_v12_way_fit as fitcode
from . import omni_v12_way_guide as guide
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/way_eval"
CLEAR = bench.CLEAR
START = 0
SIZE = 32
BLOCK = 8
PERIOD = {k: 3 for k in ("parent", *guide.KINDS)}
KINDS = list(PERIOD)
KEYS = prior.KEYS


def load_net(fit):
    dir = fitcode.ROOT / str(fit)
    cfg = f.read(dir / "plan.json")
    score = f.read(dir / "score.json")
    file = fitcode.WEIGHTS / f"guide_{fit}.pt"
    assert cfg["code"] == file_digest(Path(fitcode.__file__)) and cfg["fit"] == fit
    for k, h in cfg["modules"].items():
        assert file_digest(Path(__file__).with_name("omni_v12_" + k + ".py")) == h
    assert score["sha"] == file_digest(file)
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert ck["plan"] == score["plan"] == file_digest(dir / "plan.json")
    net = guide.Guide()
    net.load_state_dict(ck["state"])
    assert sum(p.numel() for p in net.parameters()) == cfg["params"]
    return net.eval().to(memory_format=torch.channels_last), score["sha"], cfg["parent"]


def pack(z):
    return base64.b64encode(z.numpy().astype("<f4").tobytes()).decode("ascii")


@torch.inference_mode()
def decide(net, z, g, h, kind):
    d = h.shape[-1]
    if kind == "parent":
        return cadence.decide(net, z, g, h, 3), None
    prev = torch.zeros(1, 5, 8)
    prev[0, :, :d] = torch.from_numpy(h)
    mask = torch.zeros(1, 1, 8)
    mask[:, :, :d] = 1
    act, why = guide.select(net, z, g, prev, mask, kind)
    tape = act[0, :3, :d].numpy()
    assert np.isfinite(tape).all() and np.max(abs(tape)) <= 1
    if why is None:
        return tape, None
    i, e, t, a, u = why
    assert int(i) == int((e + 0.5 * t).argmin(1))
    return tape, dict(
        index=int(i),
        error=e[0].tolist(),
        trust=t[0].tolist(),
        direct=a[0, :3, :d].tolist(),
        via=u[0, :3, :d].tolist(),
    )


@torch.inference_mode()
def trial(net, base, db, env, i, setting, kind, history):
    if kind == "parent":
        net = base
    j, x, g = db.select(i, setting)
    pair = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    events = []
    tape = []
    hit = 0
    initial = history
    while len(tape) < 50:
        if tape:
            x = env.render()[None].copy()
        tic = time.monotonic()
        if not tape:
            target = prior.encode(net, x if kind == "self" else g)
        prev = np.asarray((initial.tolist() + tape)[-5:], dtype=np.float32)
        z = prior.encode(net, x)
        block, why = decide(net, z, target, prev, kind)
        ms = (time.monotonic() - tic) * 1000
        events.append(
            dict(
                at=len(tape),
                image=f.sha(x),
                latent=pack(z),
                history=f.sha(prev),
                predictions=9 if why is not None else 0,
                why=why,
                ms=ms,
                proposed=block.tolist(),
            )
        )
        for a in block[: 50 - len(tape)]:
            tape.append(a.tolist())
            _, _, done, trunc, _ = env.step(a.astype(np.float64))
            assert not trunc
            if done:
                hit = len(tape)
                break
        if hit:
            break
    replay = fork.execute(env, db, i, j, tape)
    assert hit == replay
    return dict(
        pair=pair,
        i=i,
        j=j,
        first=hit,
        replay=replay,
        actions=tape,
        events=events,
        target=pack(target),
    )


def compare(net, base, db, env, i, setting, history):
    common = matched.CommonFrames(env)
    results = {}
    for k in KINDS:
        try:
            row = trial(net, base, db, common, i, setting, k, history)
        except AssertionError as e:
            tb = e.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if tb.tb_frame.f_code is not matched.CommonFrames.render.__code__:
                raise
            return dict(results={}, rejected=k, hits=common.hits, delta=common.max_delta)
        results[k] = row
    return dict(results=results, rejected=None, hits=common.hits, delta=common.max_delta)


def run():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True, choices=(3072, 3073, 3074), type=int)
    fit = parser.parse_args().fit
    OUT = OUT / str(fit)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    f.seed(8435)
    v10, v11, manifests, protocols, runner = bench.libraries()
    base, _, weights = prior.models(fit)
    net, trained, origin = load_net(fit)
    assert origin == weights["parent"]
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=weights["parent"],
        trained=trained,
        fit=fit,
        keys=KEYS,
        start=START,
        history=sense.DIGEST,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        size=SIZE,
        block=BLOCK,
        width=0,
        commit=PERIOD,
        budget=50,
        kinds=KINDS,
        registry=novel.REGISTRY,
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                control=core,
                coherence=visual,
                history_eval=sense,
                foundation_eval=f,
                continuation_eval=fork,
                v10=v10,
                path_repair=policy,
                path_test=prior,
                path_cadence=cadence,
                way_fit=fitcode,
                way_guide=guide,
                deadline_check=bench,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="One shared model per fit with identical online history and three-command commitments. Project versus Direct isolates the use of a visual waypoint to rank proposals. Compare to Via, to the final target metric, and to fixing the goal at the initial image. Parent uses the original four-source checkpoint. Verify common observations, actuator masks, tapes, scores and both 25 and 50 deadlines. Regression or an unmatched case bars promotion.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for lo in range(START, START + SIZE, BLOCK):
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                db = novel.Unseen(t)
                history = sense.obtain(t)
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                m = manifests.load_manifest(files[t])
                protocol = protocols.protocol_from_dict(m["protocol"], strict=True)
                assert protocol.eval_budget == 50 and protocol.success_mode == "task-sustained"
                runner._install_task_success(
                    SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)])), t, protocol
                )
                before = bench.capture(env, archive)
                tic = time.monotonic()
                for i in range(lo, lo + BLOCK):
                    for setting in spec["settings"]:
                        out = OUT / setting / t / f"case_{i:03}.json"
                        out.parent.mkdir(exist_ok=True, parents=True)
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        row = compare(net, base, db, env, i, setting, history[i])
                        save_json(out, dict(plan=lock, task=t, setting=setting, i=i, **row))
                        print(
                            t,
                            i,
                            setting,
                            [v["first"] for v in row["results"].values()],
                            row["rejected"],
                            round(time.monotonic() - tic, 1),
                            flush=True,
                        )
                after = bench.capture(env, archive)
                delta = abs(after.astype(np.int16) - before)
                assert delta.max() <= 1 and delta.mean() < 0.01
                post = dict(
                    reference=f.sha(before),
                    key=f.sha(after),
                    maximum=int(delta.max()),
                    mae=float(delta.mean()),
                )
                save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
