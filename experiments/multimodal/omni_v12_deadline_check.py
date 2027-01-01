"""Test repeating a shorter planning deadline in the same physical episode.

The episode receives 50 real commands. One schedule gives v11 a single 50
step budget. The other gives it 25 twice. At the midpoint only the planner
is restarted. The simulator, evaluator and commanded world continue. A v10
search using the same proposal count is an additional comparator.
"""

import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/deadline_checked"
ROOT = Path("scratch/v12_finalphase")
MICRO = ROOT / "models/multimodal/fiber_v11_micro_step_4dom_s0.pt"
WEIGHT = "73f0190d07d360a1e5c79aaa6478bc3463ccba4cb505f548097446ef466a8fa7"
CLEAR = ROOT / "scratch/CLEAR-LeWM"
WIDTH = 192
SIZE = 8
BLOCK = 2
KINDS = ["long", "twice", "base"]


def libraries():
    import experiments.multimodal as mm
    import fiberjepa

    fiberjepa.__path__.insert(0, str(ROOT / "fiberjepa"))
    mm.__path__.insert(0, str(ROOT / "experiments/multimodal"))
    from experiments.multimodal import omni_v10_clear_lewm_strict as v10
    from experiments.multimodal import omni_v11_holistic_clear_micro_causal as v11

    assert (
        file_digest(Path(v10.__file__)) == "1504b9c7ac202fcdc7aa747ff9f0b6f3d6e5fff058453cdc416a90fcd42b72a0"
    )
    assert (
        file_digest(Path(v11.__file__)) == "cead48719bedff2966f11ad33cc5dbbbd3c69b517318948db13b9e68c1e04ec7"
    )
    data, manifests, protocols, runner = v10._import_clear_lewm(CLEAR)
    return v10, v11, manifests, protocols, runner


def make(net, ssl, v10, v11):
    assert file_digest(MICRO) == WEIGHT
    data = torch.load(MICRO, map_location="cpu", weights_only=True)
    assert data["base_sha256"] == get.WEIGHT
    head = v11.MicroStepLatentHead(
        patch_dim=256, act_channels=8, hidden_dim=256, depth=3, grid_size=16
    ).cuda()
    head.load_state_dict(data["state"], strict=True)
    head.eval().requires_grad_(False)
    joint = v11.build_holistic_v11_planner(net, ssl, head, k_samples=WIDTH)
    base = v10.ClearStrictShortHopPlanner(net, ssl, k_samples=WIDTH)
    return base, joint


class Stream:
    def __init__(self, env, start):
        self.env = env
        self.start = start
        self.actions = []
        self.images = []
        self.decisions = []
        self.predictions = 0
        self.hits = []

    def render(self):
        x = self.start.copy() if not self.actions else self.env.render().copy()
        self.images.append(f.sha(x))
        self.decisions.append(len(self.actions))
        return x

    def step(self, u):
        assert not self.hits and len(self.actions) < 50 and np.isfinite(u).all() and abs(u).max() <= 1
        self.actions.append(u.tolist())
        _, _, hit, trunc, _ = self.env.step(u)
        assert not trunc
        if hit:
            self.hits.append(len(self.actions))
        return None, None, hit, False, None


def trial(net, base, joint, db, env, i, setting, kind):
    j, x, g = db.select(i, setting)
    pair = f.sha(np.concatenate([x, g]))
    assert not fork.execute(env, db, i, j, [])
    sensor = Stream(env, x[0])
    original = net.world.step_twin

    def count(z, vel, u, m):
        sensor.predictions += len(z)
        return original(z, vel, u, m)

    parts = []
    net.world.step_twin = count
    try:
        for budget in [25, 25] if kind == "twice" else [50]:
            past = len(sensor.actions)
            seed = 880131 + 197 * i + past
            f.seed(seed)
            tic = time.monotonic()
            if kind == "base":
                ok, at, tape = base.run_episode(sensor, g[0], db.axes, budget, seed)
                assert tape == sensor.actions
                alpha = None
            else:
                q = joint.run_episode_v11(sensor, g[0], db.axes, budget, seed)
                alpha = q["alpha_obj"]
                ok, at = q["solved"], q["first_hit"]
            end = len(sensor.actions)
            assert end - past == (at if ok else budget) and bool(sensor.hits) == ok
            parts.append(
                dict(start=past, end=end, budget=budget, seed=seed, alpha=alpha, wall=time.monotonic() - tic)
            )
            if ok:
                break
    finally:
        del net.world.step_twin
    hit = sensor.hits[0] if sensor.hits else 0
    replay = fork.execute(env, db, i, j, sensor.actions)
    assert hit == replay
    return dict(
        i=i,
        j=j,
        pair=pair,
        first=hit,
        replay=replay,
        actions=sensor.actions,
        pictures=sensor.images,
        decisions=sensor.decisions,
        parts=parts,
        predictions=sensor.predictions,
    )


def capture(env, archive):
    t = archive.task
    src = f.BASE / f"results/multimodal/omni_v5/joint/fiber_v5_omni/{t}_omni_cem.json"
    ref = f.read(f.OUT.parent / "rgb_drift/rtx.json")["inputs"][t]
    assert file_digest(src) == ref["input"]
    original = f.read(src)["records"]
    images = []
    for i in range(8):
        f.seed(125900 + i)
        archive.configure(env, i, i)
        a = env.render().copy()
        for u in original[i]["actions"][:4]:
            env.step(np.asarray(u, dtype=np.float64))
        images.append(np.stack([a, env.render().copy()]))
    return np.stack(images)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.33)
    f.seed(8435)
    v10, v11, manifests, protocols, runner = libraries()
    net, ssl = get.load()
    base, joint = make(net, ssl, v10, v11)
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        micro=WEIGHT,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        size=SIZE,
        block=BLOCK,
        width=WIDTH,
        rounds=3,
        kinds=KINDS,
        registry=novel.REGISTRY,
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                recourse_eval=get,
                foundation_eval=f,
                continuation_eval=fork,
                v10=v10,
                v11=v11,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="Development starts 0..7, two goal settings. Strict predicates from public repository 18275b66b with new episode pairs. Archived initial images. Long vs twice primary. Track v10 base as well. Paired at 25 and 50. Preserve each task and both settings. Count commands and forecast steps.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for lo in range(0, SIZE, BLOCK):
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                db = novel.Unseen(t)
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                m = manifests.load_manifest(files[t])
                protocol = protocols.protocol_from_dict(m["protocol"], strict=True)
                assert protocol.eval_budget == 50 and protocol.success_mode == "task-sustained"
                runner._install_task_success(
                    SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)])), t, protocol
                )
                before = capture(env, archive)
                tic = time.monotonic()
                for i in range(lo, lo + BLOCK):
                    for setting in spec["settings"]:
                        for kind in KINDS:
                            out = OUT / setting / t / kind / f"case_{i:03}.json"
                            out.parent.mkdir(exist_ok=True, parents=True)
                            if out.exists():
                                assert f.read(out)["plan"] == lock
                                continue
                            row = trial(net, base, joint, db, env, i, setting, kind)
                            save_json(out, dict(plan=lock, task=t, setting=setting, kind=kind, **row))
                            print(
                                t,
                                i,
                                setting,
                                kind,
                                row["first"],
                                row["predictions"],
                                round(time.monotonic() - tic, 1),
                                flush=True,
                            )
                after = capture(env, archive)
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
