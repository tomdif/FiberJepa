"""Continue the same exact-match comparison on the remaining complete
four-environment blocks. The interrupted block remains separate. Each trial
uses the original equality checks without modification. An assertion rejects
a group and is recorded before moving on to subsequent groups.
"""

import time
from pathlib import Path

import cv2
import torch

from fiber import evaluate
from fiberjepa import omni_v6

from . import omni_v12_wider as w
from .omni_v12_wider import (
    SOURCE,
    expand,
    f,
    file_digest,
    fork,
    isolated,
    method,
    original,
    save_json,
    trial,
)

ROOT = w.ROOT.parent / "extra408"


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
        original=file_digest(Path(w.__file__)),
        first_block=8,
        from_plan=src,
        suffix=expand(p["cfg"]),
        prefix=method.PREFIX,
        device=torch.cuda.get_device_name(),
        purpose="Equal forecast trajectory count per late decision. Compare original, persist and wider. Development indices 8 to 31 per task and setting. Block 0 failed the exact prefix match and remains separate. Prefix replay only for already finished trials. No reuse of environment state.",
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / "plan.json"
    if dest.exists():
        assert f.read(dest) == spec
    else:
        save_json(dest, spec)
    lock = file_digest(dest)
    for first in range(8, 32, 8):
        for task in p["tasks"]:
            local = Path("checks") / task / f"block_{first:03}.json"
            failed = ROOT / "rejected" / local
            if failed.exists():
                assert f.read(failed)["plan"] == lock
                continue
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
            except AssertionError as error:
                failed.parent.mkdir(parents=True, exist_ok=True)
                save_json(failed, dict(plan=lock, info=str(error), task=task, first=first))
                print("rejected", first, task, str(error), flush=True)
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
