"""Use extra 72 post-prefix forecasts for 24 more candidates in each round.
Compare to the original and interruption reranker on previously registered
development pairs. Replay all prefixes, recompute the planner cache from
received RGB only when it will be used, and verify each generated action.
"""

import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation as method
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_isolated as isolated
from . import omni_v12_novel as original
from .omni_v12_cache import file_digest, save_json

SOURCE = f.OUT.parent / "isolated/new384"
ROOT = f.OUT.parent / "comparison/equal408"


def synced(env, db, i, j, tape):
    """Replay with the same number and placement of render calls as the original decision loop."""
    f.seed(125900 + i)
    db.configure(env, i, j)
    for step, u in enumerate(tape, 1):
        if (step - 1) % 4 == 0:
            env.render()
        _, _, hit, trunc, _ = env.step(np.asarray(u, dtype=np.float64))
        assert not trunc
        if hit:
            return step
    return 0


def expand(cfg):
    assert cfg == dict(k_samples=384, flow_samples=80, cem_rounds=3)
    return dict(cfg, k_samples=408)


def trial(env, db, model, rec, cfg):
    prefix = rec["prefix"]
    i = prefix["i"]
    j, x, g = db.select(i, prefix["setting"])
    assert prefix["pair"] == f.sha(np.concatenate([x, g])) and prefix["j"] == j
    if prefix["first"]:
        assert prefix["first"] == synced(env, db, i, j, prefix["actions"]) and not rec["branches"]
        return dict(first=prefix["first"], early=True)
    assert len(prefix["actions"]) == method.PREFIX
    assert synced(env, db, i, j, []) == 0
    env.render()
    agent = f.actor.OmniTransfer(model, **cfg)
    tape = []
    clock = []
    while len(tape) < method.PREFIX:
        if tape:
            x = env.render()[None]
        assert f.sha(x) == prefix["pictures"][len(tape) // 4], ("prefix image", i, len(tape))
        done, elapsed = fork.block(env, agent, db, i, x, g, tape)
        assert not done and tape[-4:] == prefix["actions"][len(tape) - 4 : len(tape)], (
            "prefix action",
            i,
            len(tape),
        )
        clock.append(elapsed)
    # The first increase in the proposal count occurs after the shared prefix.
    alt = f.actor.OmniTransfer(model, **expand(cfg))
    alt._ep_cache = copy.deepcopy(agent._ep_cache)
    ms = []
    h = []
    pictures = []
    while len(tape) < 50:
        x = env.render()[None]
        pictures.append(f.sha(x))
        if len(tape) == method.PREFIX:
            assert all(v["pictures"][0] == pictures[0] for v in rec["branches"].values()), ("branch image", i)
        done, elapsed = fork.block(env, alt, db, i, x, g, tape)
        ms.append(elapsed)
        state = next(iter(alt._ep_cache.values()))
        assert state["prev_elites"].shape[0] == 24
        h.append(state["prev_elites"].shape[1])
        if done:
            break
    first = len(tape) if done else 0
    replay = synced(env, db, i, j, tape)
    assert first == replay
    return dict(
        first=first,
        early=False,
        replay=replay,
        prefix_ms=clock,
        ms=ms,
        h=h,
        pictures=pictures,
        actions=tape[method.PREFIX :],
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.27)
    f.seed(8435)
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    p = f.read(SOURCE / "plan.json")
    src = file_digest(SOURCE / "plan.json")
    assert p["model"] == f.WEIGHT and p["registry"] == original.REGISTRY
    assert (p["lo"], p["hi"], p["block"]) == (0, 32, 8)
    for key, mod in dict(code=original, actor=method, paired=fork, pilot=f, base=f.actor).items():
        assert p[key] == file_digest(Path(mod.__file__))
    spec = dict(
        model=f.WEIGHT,
        code=file_digest(Path(__file__)),
        from_plan=src,
        suffix=expand(p["cfg"]),
        prefix=method.PREFIX,
        device=torch.cuda.get_device_name(),
        purpose="Equal forecast trajectory count per late decision. Compare original, persist and wider. All 32 development pairs per task and setting. Prefix replay only for already finished trials. No reuse of environment state.",
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / "plan.json"
    if dest.exists():
        assert f.read(dest) == spec
    else:
        save_json(dest, spec)
    lock = file_digest(dest)
    for first in range(0, 32, 8):
        for task in p["tasks"]:
            local = Path("checks") / task / f"block_{first:03}.json"
            if (ROOT / local).exists():
                assert f.read(ROOT / local)["plan"] == lock
                continue
            if not (SOURCE / local).exists():
                print("awaiting original", task, first, flush=True)
                return
            guard = f.read(SOURCE / local)
            assert guard["plan"] == src and guard["before"] == guard["after"]
            (ROOT / local).parent.mkdir(exist_ok=True, parents=True)
            start = time.monotonic()
            env = evaluate.make_env(task)
            try:
                archive = f.Packed(task, "joint")
                before = isolated.probe(env, archive, "rtx")
                assert before == guard["before"]
                db = original.Unseen(task)
                for i in range(first, first + 8):
                    for setting in p["settings"]:
                        sub = Path(setting) / task / f"case_{i:03}.json"
                        path = ROOT / sub
                        path.parent.mkdir(exist_ok=True, parents=True)
                        evidence = file_digest(SOURCE / sub)
                        if path.exists():
                            assert f.read(path)["plan"] == lock and f.read(path)["source"] == evidence
                            continue
                        rec = f.read(SOURCE / sub)
                        assert (
                            rec["plan"] == src
                            and rec["task"] == task
                            and rec["prefix"]["setting"] == setting
                            and rec["prefix"]["i"] == i
                        )
                        result = trial(env, db, model, rec, p["cfg"])
                        save_json(path, dict(plan=lock, source=evidence, **result))
                        print(
                            task, setting, i, result["first"], round(time.monotonic() - start, 1), flush=True
                        )
                after = isolated.probe(env, archive, "rtx")
                assert before == after
                save_json(
                    ROOT / local,
                    dict(
                        plan=lock,
                        source=file_digest(SOURCE / local),
                        before=before,
                        after=after,
                        seconds=time.monotonic() - start,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
