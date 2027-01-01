"""Paired tests of broader temporal coverage at the same training budget."""

import argparse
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
from . import omni_v12_temporal_fit as training
from . import omni_v12_way_eval as way
from . import omni_v12_way_fit as fitcode
from . import omni_v12_way_guide as guide
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/temporal_eval"
CLEAR = bench.CLEAR
START = 0
SIZE = 32
BLOCK = 8
PERIOD = {k: 3 for k in ("previous", "original", "expanded", "original_blank", "expanded_blank")}
KINDS = list(PERIOD)
KEYS = prior.KEYS


def load_net(fit, mode):
    assert mode in training.MODES
    dest = training.ROOT / mode / str(fit)
    weights = training.WEIGHTS / f"{mode}_{fit}.pt"
    spec = f.read(dest / "plan.json")
    info = f.read(dest / "score.json")
    assert (
        spec["code"] == file_digest(Path(training.__file__)) and spec["mode"] == mode and spec["fit"] == fit
    )
    assert all(
        h == file_digest(Path(__file__).with_name("omni_v12_" + k + ".py"))
        for k, h in spec["modules"].items()
    )
    assert info["sha"] == file_digest(weights)
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    assert info["plan"] == file_digest(dest / "plan.json") == ck["plan"]
    net = guide.Guide()
    net.load_state_dict(ck["state"])
    return net.eval().to(memory_format=torch.channels_last), info["sha"], spec["parent"]


class Blank:
    def __init__(self, base):
        self.base = base

    def select(self, i, setting):
        j, x, _ = self.base.select(i, setting)
        return j, x, x

    def __getattr__(self, key):
        return getattr(self.base, key)


def trial(net, base, db, env, i, setting, kind, history):
    hide = kind.endswith("_blank")
    model = net[kind.split("_")[0]]
    row = way.trial(model, None, Blank(db) if hide else db, env, i, setting, "direct", history)
    j, x, g = db.select(i, setting)
    assert j == row["j"]
    row["input_pair"] = row["pair"]
    row["pair"] = f.sha(np.concatenate([x, g]))
    return row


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
    base = None
    net = {}
    trained = {}
    net["previous"], trained["previous"], parent = way.load_net(fit)
    for mode in training.MODES:
        net[mode], trained[mode], origin = load_net(fit, mode)
        assert origin == trained["previous"]
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=parent,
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
                way_eval=way,
                temporal_fit=training,
                way_guide=guide,
                deadline_check=bench,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="One universal model per fit per condition. Compare the existing nine-source direct controller against the same number of further updates on the original or expanded training windows. Additional controls replace the target with the initial observation. Same action history and three commands between decisions. Verify replay and compare at both deadlines. A lost success or a mismatched observation precludes promotion.",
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
