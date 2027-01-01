"""Fresh planning on the first eight registered RGB pairs per task.
Preserve reference search width, observations, mixed precision and action
cadence. Compare batches of eight and one. This probes reproducibility,
not new generalization.
"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v5

from . import omni_v12_foundation_eval as f
from .omni_v12_cache import file_digest, save_json
from .omni_v12_custody import V5


class Indexed:
    def __init__(self, task, group):
        self.task = task
        self.db = f.Packed(task, group)
        self.act = np.zeros((0, self.db.axes), dtype=np.float32)
        self.episodes = SimpleNamespace(ep=self.db.fields["episode"], st=self.db.fields["start"])
        self.index = {int(i): j for j, i in enumerate(self.db.fields["row"])}
        self.index.update({int(i) + 25: j + 256 for j, i in enumerate(self.db.fields["row"])})
        assert len(self.index) == 512
        self.episodes = SimpleNamespace(
            ep={int(v): int(e) for v, e in zip(self.db.fields["row"], self.episodes.ep)},
            st={int(v): int(s) for v, s in zip(self.db.fields["row"], self.episodes.st)},
        )

    def frames(self, rows):
        return self.db.images[[self.index[int(i)] for i in rows]].copy()

    def configure(self, env, row, d, seed):
        i = self.index[int(row)]
        assert d == 25 and seed == 920103 + i
        self.db.configure(env, i, i)


def run(a):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(a.limit)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    net = omni_v5.load(
        Path("models/multimodal/fiber_v5_omni.pt"), sha256=V5, device="cuda", attach_ssl=True
    ).model
    net._ssl.load_vision()
    net.eval().requires_grad_(False)
    root = f.OUT.parent / "width" / f"w{a.width}_b{a.batch}_{a.run}"
    root.mkdir(parents=True, exist_ok=True)
    for task in ["pusht", "tworoom", "reacher", "cube"]:
        db = Indexed(task, "joint")
        cfg = dict(variant="reference", k_samples=a.width, flow_samples=min(80, a.width // 3), cem_rounds=3)
        rec = []
        times = []
        envs = []
        try:
            for _ in range(a.batch):
                envs.append(evaluate.make_env(task))
            actor = f.actor.OmniTransfer(net, **cfg)
            torch.manual_seed(789123 + a.run)
            tic = time.monotonic()
            for idx in range(0, 8, a.batch):
                rows = db.db.fields["row"][idx : idx + a.batch]
                r, t = evaluate.solve_batch(
                    actor,
                    db,
                    rows,
                    920103 + idx,
                    d=25,
                    budget=50,
                    commit=4,
                    history=False,
                    save_actions=True,
                    pool=envs,
                )
                rec.extend(r)
                times.extend(t)
            elapsed = time.monotonic() - tic
            replay = []
            for i, m in enumerate(rec):
                env = envs[0]
                db.db.configure(env, i, i)
                h = 0
                for j, u in enumerate(m["actions"], 1):
                    _, _, end, timed, _ = env.step(np.asarray(u, np.float64))
                    assert not timed
                    if end:
                        h = j
                        break
                replay.append(h)
        finally:
            for e in envs:
                evaluate.close_env(e)
        seen = [r["first_hit"] for r in rec]
        dest = root / f"{task}.json"
        data = dict(
            code=file_digest(Path(__file__)),
            actor=file_digest(Path(f.actor.__file__)),
            runner=file_digest(Path(f.__file__)),
            device=torch.cuda.get_device_name(),
            source=file_digest(f.SOURCE / f"{task}.json"),
            model=V5,
            batch=a.batch,
            run=a.run,
            config=cfg,
            peak=torch.cuda.max_memory_allocated(),
            seconds=elapsed,
            times=times,
            records=rec,
            replay=replay,
        )
        if dest.exists():
            old = f.read(dest)
            assert old["code"] == data["code"] and old["source"] == data["source"]
        else:
            save_json(dest, data)
        print(task, sum(t > 0 for t in seen), seen, replay, "GB", round(data["peak"] / 1e9, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, choices=[1, 4, 8], default=8)
    p.add_argument("--width", type=int, choices=[144, 384], default=384)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--limit", type=float, default=0.68)
    run(p.parse_args())
