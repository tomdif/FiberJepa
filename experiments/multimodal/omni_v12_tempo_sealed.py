"""Final locked v6 comparison on all registered starts from 64 to 191.

No tuning or model selection here. No retries for failed image checks.
All aggregate decisions wait for the last block.
"""

import time
import traceback
from pathlib import Path

import cv2
import torch

from fiber import data, evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_tempo as method
from . import omni_v12_tempo_eval as prior
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "reactive/sealed"
BLOCK = prior.BLOCK
SIZE = 128
trial = prior.trial


class Reserved(novel.Unseen):
    def select(self, i, setting):
        assert setting in ("standard", "cross") and 64 <= i < 192
        j = i if setting == "standard" else (i // 16) * 16 + (i + 7) % 16
        assert 64 <= j < 192 and i // 16 == j // 16
        return j, self.images[i : i + 1].copy(), self.images[192 + j : 193 + j].copy()

    def configure(self, env, i, j):
        assert 64 <= i < 192 and 64 <= j < 192 and i // 16 == j // 16
        self._f = {k: {0: v[i], 25: v[192 + j]} for k, v in self.fields.items()}
        data.Archive.configure(self, env, 0, 25, 920103 + i)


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
        description="One v6 across domains. Frozen original single-pass direct head through command 28. Then one 84-path batch of two-block predictions for each variant. No extra physical probes. Preserve all 25-command outcomes by construction. Report each domain and both budgets. Sealed comparison across 1024 trials. No tuning or selection on interim data.",
    )
    old = f.read(prior.ROOT / "plan.json")
    assert old["code"] == file_digest(Path(prior.__file__))
    assert all(old[k] == v for k, v in spec.items() if k not in {"code", "size", "description"})
    spec.update(
        index_start=64,
        order="128 consecutive reserved episodes per domain in eight blocks of 16, each used in both settings. Same goal derangement as the screening test.",
        analysis="Report paired gain on all cases. Equal-weight domains, equal-weight settings. Resample groups of 16 within each domain keeping both settings together, 50000 bootstrap draws seeded 23887. Provide pooled CI and per-domain descriptive intervals. No claims from controls or multiple comparisons.",
        incomplete="Only a renderer matching failure may be quarantined. Include pessimistic and optimistic bounds for all missing pairs at both budgets. Failure of any integrity check prevents promotion.",
        controls="Compare shuffled and nominal unchanged, equal number of forecasts, and measure latency versus the unmodified direct policy. Shuffled must be beaten before crediting spatial weighting.",
        prior=file_digest(prior.ROOT / "plan.json"),
        criterion="Fixed split versus direct only. Require pooled paired 95 percent lower limit above zero at 50, identical prefix through 28, zero observed lost cases, no setting or domain losses, and retention checks before considering a separate slower option. The fast path remains unchanged.",
    )
    path = ROOT / "plan.json"
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for first in range(64, 64 + SIZE, BLOCK):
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
                db = Reserved(t)
                for i in range(first, first + BLOCK):
                    for setting in spec["settings"]:
                        out = ROOT / setting / t / f"case_{i:03}.json"
                        out.parent.mkdir(exist_ok=True, parents=True)
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        try:
                            info = trial(env, db, model, i, setting)
                        except AssertionError as e:
                            loc = traceback.extract_tb(e.__traceback__)[-1]
                            if (
                                Path(loc.filename).resolve() != Path(matched.__file__).resolve()
                                or loc.name != "render"
                                or "max_delta" not in loc.line
                            ):
                                raise
                            info = dict(rejected="inconsistent common RGB", i=i, results={})
                        save_json(out, dict(plan=lock, task=t, setting=setting, **info))
                        print(
                            t,
                            setting,
                            i,
                            "logged" if info["results"] else "RGB mismatch",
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
