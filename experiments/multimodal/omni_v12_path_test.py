"""Isolated development comparison of shared action tape correction policies."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn

from fiber import evaluate

from . import omni_v12_coherence as visual
from . import omni_v12_continuation_eval as fork
from . import omni_v12_control as core
from . import omni_v12_deadline_check as bench
from . import omni_v12_foundation_eval as f
from . import omni_v12_history_eval as sense
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_path_repair as policy
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/path_test"
CLEAR = bench.CLEAR
START = 0
SIZE = 32
BLOCK = 8
KINDS = ["initial", "feedback", "blank", "guarded", "self"]
KEYS = "15f021c6a84be2b6fb1ce725160825307ed39e081a45c0ed68f87fbf173ab2ed"
MODELS = Path("scratch/v12_correct")


def build(cfg):
    net = core.DirectJEPA(**cfg)

    def replace(module):
        for k, layer in module.named_children():
            if isinstance(layer, nn.BatchNorm2d):
                setattr(module, k, nn.GroupNorm(8, layer.num_features))
            else:
                replace(layer)

    replace(net.encoder)
    return net.eval().to(memory_format=torch.channels_last)


def models(fit):
    key = MODELS / "keys.sha"
    assert file_digest(key) == KEYS
    for line in key.read_text().splitlines():
        sha, name = line.split()
        assert file_digest(MODELS / name) == sha
    parent = MODELS / f"integral/integral_{fit}"
    plan = f.read(parent / "plan.json")
    assert plan["fit"] == fit and plan["mode"] == "integral"
    assert plan["modules"]["coherence"] == file_digest(Path(visual.__file__)) and plan["modules"][
        "control"
    ] == file_digest(Path(core.__file__))
    cert = f.read(parent / "ema_9600.json")
    ck = torch.load(parent / "ema_9600.pt", weights_only=True, map_location="cpu")
    assert ck["plan"] == cert["plan"] == file_digest(parent / "plan.json")
    assert cert["sha"] == file_digest(parent / "ema_9600.pt")
    net = build(plan["cfg"])
    net.load_state_dict(ck["state"])
    heads = {}
    sha = {"parent": cert["sha"]}
    for mode in policy.MODES:
        w = MODELS / f"path_bank/repair_{fit}_{mode}.pt"
        record = MODELS / f"comparison/path_repair/{fit}/{mode}"
        cfg = f.read(record / "protocol.json")
        assert (
            cfg["fit"] == fit and cfg["mode"] == mode and cfg["source"] == file_digest(Path(policy.__file__))
        )
        ck = torch.load(w, weights_only=True, map_location="cpu")
        assert ck["parent"] == cfg["parent"] == cert["sha"] and ck["protocol"] == file_digest(
            record / "protocol.json"
        )
        sha[mode] = file_digest(w)
        assert sha[mode] == f.read(record / "score.json")["sha"]
        heads[mode] = policy.Repair().eval()
        heads[mode].load_state_dict(ck["head"])
    return net, heads, sha


def encode(net, x):
    assert x.shape == (1, 224, 224, 3) and x.dtype == np.uint8
    return net.encoder(torch.from_numpy(cv2.resize(x[0], (112, 112), interpolation=cv2.INTER_AREA))[None])


@torch.inference_mode()
def decide(net, heads, z, g, history, kind):
    axes = history.shape[-1]
    mask = torch.zeros(1, 1, 5)
    mask[:, :, :axes] = 1
    prev = torch.zeros(1, 5, 5)
    prev[0, :, :axes] = torch.from_numpy(history)
    base, end = policy.unroll(net, z, g, prev, mask)
    use = kind != "initial"
    candidate = base
    before = float(policy.distance(end, g))
    after = None
    if use:
        mode = "blank" if kind == "blank" else "feedback"
        feat = policy.features(z, g, prev, base, end, mode)
        candidate = policy.correct(heads[mode](feat), base, mask)
        if kind == "guarded":
            _, next_end = policy.unroll(net, z, g, prev, mask, candidate)
            after = float(policy.distance(next_end, g))
            use = after < 0.75 * before
    act = (candidate if use else base)[0, :, :axes].numpy()
    assert np.isfinite(act).all() and np.max(abs(act)) <= 1
    return act, dict(
        z=z[0].tolist(),
        past=history.tolist(),
        active=use,
        before=before,
        after=after,
        original=f.sha(base[0, :, :axes].numpy().copy()),
        proposal=f.sha(candidate[0, :, :axes].numpy().copy()),
    )


@torch.inference_mode()
def trial(net, heads, db, env, i, setting, kind, history):
    j, x, g = db.select(i, setting)
    pair = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    events = []
    tape = []
    hit = 0
    while len(tape) < 50:
        if tape:
            x = env.render()[None].copy()
        prev = np.asarray(tape[-5:], dtype=np.float32) if tape else history
        tic = time.monotonic()
        if not tape:
            target = encode(net, x if kind == "self" else g)
        block, row = decide(net, heads, encode(net, x), target, prev, kind)
        ms = (time.monotonic() - tic) * 1000
        events.append(dict(**row, at=len(tape), image=f.sha(x), ms=ms))
        for a in block:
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
        pair=pair, i=i, j=j, first=hit, replay=replay, actions=tape, events=events, target=target[0].tolist()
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
    net, base, weights = models(fit)
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=weights,
        fit=fit,
        keys=KEYS,
        start=START,
        history=sense.DIGEST,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        size=SIZE,
        block=BLOCK,
        width=0,
        commit=25,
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
                deadline_check=bench,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="One joint policy per fit. Compare feedback to initial at 50 plus paired retention at 25. Blank hides the forecast endpoint. Guarded requires a 25 percent predicted distance drop. Self sets the goal to the initial image in feedback. History ends before the initial row. Only complete matched blocks. Any earlier hit lost or failed image check disallows adoption.",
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
