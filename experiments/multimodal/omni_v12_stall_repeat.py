"""Frozen stall rule on different starts with all three student fits."""

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v5

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_stall as method
from . import omni_v12_tempo_sealed as panel
from .omni_v12_cache import file_digest, save_json

WEIGHT = "0bfdcf569d89c9db2d4867c0314bf6554804f00cf95dce9cd3c61b49465dcf96"
BASE = f.BASE / "models/multimodal/fiber_v10_clear_excluded_s0.pt"
ROOT = f.OUT.parent / "comparison/stall_repeat"
BLOCK = 4
SIZE = 32
START = 64
SEEDS = method.training.SEEDS
KINDS = ["direct", *[f"{k}_{s}" for k in method.KINDS[1:] for s in SEEDS]]


def fits():
    heads = {}
    hashes = {}
    fit = method.training.OUT / "plan.json"
    p = f.read(fit)
    assert p["model"] == WEIGHT and p["code"] == file_digest(Path(method.training.__file__))
    assert p["policy"] == file_digest(Path(method.policy.__file__))
    for k in KINDS[1:]:
        name, s = k.split("_")
        src = method.training.OUT / name / f"seed_{s}.pt"
        r = f.read(src.with_suffix(".json"))
        assert r["sha"] == file_digest(src) and r["plan"] == file_digest(fit)
        v = torch.load(src, weights_only=True, map_location="cpu")
        assert v["seed"] == int(s) and v["kind"] == name and v["plan"] == r["plan"]
        head = method.policy.Innovation()
        head.load_state_dict(v["state"])
        heads[k] = {name: head.eval().cuda().requires_grad_(False)}
        hashes[k] = r["sha"]
    return heads, hashes


def load():
    assert file_digest(BASE) == WEIGHT
    raw = torch.load(BASE, weights_only=True, map_location="cpu")
    ck = raw["meta"]
    split = f.read(BASE.with_suffix(".train_split.json"))
    for t in f.TASKS:
        train = split[t]["train_episodes"]
        assert (
            hashlib.sha256(np.asarray(train, dtype="<i4").tobytes()).hexdigest()
            == ck["train_split_sha256"][t]
        )
        file = f.BASE / f"results/multimodal/omni_v12/fresh/{t}.json"
        assert file_digest(file) == novel.REGISTRY[t] and set(train).isdisjoint(f.read(file)["episode"])
    cfg = omni_v5.OmniV5Config(**raw["omni5_config"])
    mod = omni_v5.OmniV5Module(cfg).cuda()
    mod.load_state_dict(raw["omni5_state"], strict=True)
    mod.eval().requires_grad_(False)
    ssl = omni_v5.PureSSLLargeBackbones(cfg.dinov2_id, cfg.wavlm_id, cfg.roberta_id).cuda()
    ssl.load_vision()
    return mod, ssl


def trial(env, db, net, ssl, kind, i, setting, heads):
    j, x, g = db.select(i, setting)
    key = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    runner = method.Planner(net, ssl, kind.split("_")[0], heads.get(kind, {}))
    ms = []
    tape = []
    pictures = []
    while len(tape) < 50:
        if tape:
            x = env.render()[None]
        pictures.append(f.sha(x))
        done, elapsed = fork.block(env, runner, db, i, x, g, tape)
        ms.append(elapsed)
        if done:
            break
    first = len(tape) if done else 0
    replay = fork.execute(env, db, i, j, tape)
    assert first == replay
    return dict(
        pair=key,
        i=i,
        j=j,
        ms=ms,
        events=runner.events,
        actions=tape,
        first=first,
        replay=replay,
        pictures=pictures,
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    f.seed(8435)
    net, ssl = load()
    heads, hashes = fits()
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = ROOT / "plan.json"
    meta = dict(
        model=WEIGHT,
        weights=hashes,
        training=file_digest(method.training.OUT / "plan.json"),
        fit=SEEDS,
        settings=["standard", "cross"],
        tasks=f.TASKS,
        kinds=KINDS,
        block=BLOCK,
        size=SIZE,
        start=START,
        prefix=method.PREFIX,
        width=method.WIDTH,
        horizon=method.LENGTH,
        budget=50,
        commit=4,
        source=file_digest(Path(__file__)),
        versions={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                tempo_sealed=panel,
                matched=matched,
                stall=method,
                shortcut_direct=method.study,
                clock_policy=method.policy.prior,
                transport_policy=method.policy,
                shortcut_fit=method.training,
                transport_direct=method.parent,
                transport_fit=method.parent.training,
                recourse=method.base,
                omni_v5=omni_v5,
                continuation_eval=fork,
                foundation_eval=f,
            ).items()
        },
        device=torch.cuda.get_device_name(),
        registry=novel.REGISTRY,
        criterion="Reuse v6 reserve panel 64 through 95, different from shortcut and stall development. Keep the same seven-source students and stall criterion. Compare both methods and all three fits on identical images. Defaults, 50 commands, exact prefix through 28 and shared hits during that prefix. Report all cases, common gains and union of losses for each method, no promotion if one regression or unresolved pair. Wait for every block.",
    )
    if plan.exists():
        assert f.read(plan) == meta
    else:
        save_json(plan, meta)
    lock = file_digest(plan)
    for lo in range(START, START + SIZE, BLOCK):
        for t in f.TASKS:
            guard = ROOT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                db = panel.Reserved(t)
                tic = time.monotonic()
                for i in range(lo, lo + BLOCK):
                    for setting in meta["settings"]:
                        dst = ROOT / setting / t / f"case_{i:03}.json"
                        dst.parent.mkdir(exist_ok=True, parents=True)
                        if dst.exists():
                            assert f.read(dst)["plan"] == lock
                            continue
                        common = matched.CommonFrames(env)
                        rows = {}
                        rejected = None
                        for k in KINDS:
                            if "direct" in rows and 0 < rows["direct"]["first"] <= method.PREFIX:
                                break
                            try:
                                row = trial(common, db, net, ssl, k, i, setting, heads)
                            except AssertionError as e:
                                tb = e.__traceback__
                                while tb.tb_next:
                                    tb = tb.tb_next
                                if tb.tb_frame.f_code is not matched.CommonFrames.render.__code__:
                                    raise
                                rows = {}
                                rejected = k
                                break
                            rows[k] = row

                        save_json(
                            dst,
                            dict(
                                plan=lock,
                                task=t,
                                setting=setting,
                                i=i,
                                results=rows,
                                rejected=rejected,
                                max_delta=common.max_delta,
                                hits=common.hits,
                            ),
                        )
                        print(
                            t,
                            setting,
                            i,
                            [x["first"] for x in rows.values()],
                            round(time.monotonic() - tic, 1),
                            flush=True,
                        )
                post = matched.probe(env, archive, "rtx")
                save_json(
                    guard,
                    dict(
                        plan=lock,
                        before=pre,
                        after=post,
                        seconds=time.monotonic() - tic,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
