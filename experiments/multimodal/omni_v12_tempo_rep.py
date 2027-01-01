"""Independent development replication of the locked direct recovery controller.
All new starts and all goals use episode indices 32 through 63. No further tuning.
"""

import time
from pathlib import Path

import cv2
import torch

from fiber import evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_tempo as method
from . import omni_v12_tempo_eval as prior
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "reactive/replica"
BLOCK = prior.BLOCK
SIZE = prior.SIZE
trial = prior.trial


def run():
    f.BASE = Path(".")
    f.SOURCE = f.BASE / "results/multimodal/omni_v12/foundation"
    f.MODEL = f.BASE / "models/multimodal/fiber_v6_omni.pt"
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    f.seed(8435)
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    ROOT.mkdir(exist_ok=True, parents=True)
    spec = dict(
        model=f.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(mod.__file__))
            for k, mod in dict(
                tempo=method, novel=novel, matched=matched, foundation_eval=f, continuation_eval=fork
            ).items()
        },
        release=file_digest(Path(method.release.__file__)),
        registry=novel.REGISTRY,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        kinds=method.MODES,
        primary="split",
        device=torch.cuda.get_device_name(),
        size=SIZE,
        block=BLOCK,
        prefix=method.PREFIX,
        description="One v6 across domains. Frozen original single-pass direct head through command 28. Then one 84-path batch of two-block predictions for each variant. No extra physical probes. Preserve all 25-command outcomes by construction. Report each domain and both budgets. Screening cases only.",
    )
    old = f.read(prior.ROOT / "plan.json")
    assert old["code"] == file_digest(Path(prior.__file__))
    assert all(old[k] == v for k, v in spec.items() if k != "code")
    spec.update(
        index_start=32,
        prior=file_digest(prior.ROOT / "plan.json"),
        criterion="Compare fixed split versus direct. Record wins and losses and require no regression at either budget in each task. Compare shuffled and nominal without changing controller. Cluster over starting and goal reuse.",
    )
    path = ROOT / "plan.json"
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for first in range(32, 32 + SIZE, BLOCK):
        for t in f.TASKS:
            guard = ROOT / "checks" / t / f"block_{first:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            tic = time.monotonic()
            env = evaluate.make_env(t)
            try:
                archive = f.Packed(t, "joint")
                before = matched.probe(env, archive, "a100")
                db = novel.Unseen(t)
                for i in range(first, first + BLOCK):
                    for setting in spec["settings"]:
                        out = ROOT / setting / t / f"case_{i:03}.json"
                        out.parent.mkdir(exist_ok=True, parents=True)
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        info = trial(env, db, model, i, setting)
                        save_json(out, dict(plan=lock, task=t, setting=setting, **info))
                        print(
                            t,
                            setting,
                            i,
                            {k: x["first"] for k, x in info["results"].items()},
                            round(time.monotonic() - tic, 2),
                            flush=True,
                        )
                after = matched.probe(env, archive, "a100")
                save_json(
                    guard,
                    dict(
                        plan=lock,
                        before=before,
                        after=after,
                        seconds=time.monotonic() - tic,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
