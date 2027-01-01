"""Recheck every rejected recording using a new simulator instance per replay."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from . import omni_v12_day_replay as test
from .omni_v12_cache import file_digest, save_json

run = test.run
f = run.f
OUT = test.OUT.parent / "day_cold"


def run_all():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _, _, manifests, protocols, runner = run.bench.libraries()
    OUT.mkdir(parents=True, exist_ok=True)
    for file in sorted(test.OUT.glob("block_*.json")):
        dest = OUT / file.name
        if dest.exists():
            continue
        archived = f.read(file)
        assert archived["code"] == file_digest(Path(test.__file__)) and archived["source"] == file_digest(
            Path(run.__file__)
        )
        rows = []
        for row in archived["rows"]:
            t = row["task"]
            i = row["i"]
            db = run.novel.Unseen(t)
            protocol = protocols.protocol_from_dict(
                manifests.load_manifest(run.CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json")["protocol"],
                strict=True,
            )
            trial = row["trial"]
            shots = []
            images = {}
            for n in range(5):
                f.seed(8435)
                env = run.evaluate.make_env(t)
                try:
                    runner._install_task_success(
                        SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)])),
                        t,
                        protocol,
                    )
                    shots.append(test.repeat(env, db, i, trial["j"], trial["actions"], images))
                finally:
                    run.evaluate.close_env(env)
            rows.append(dict(task=t, s=row["s"], i=i, fit=row["fit"], repeats=shots))
            print(
                t,
                i,
                row["fit"],
                [u["first"] for u in shots],
                max([0] + [fr["reset"]["maximum"] for q in shots for fr in q["rows"]]),
                flush=True,
            )
        save_json(dest, dict(code=file_digest(Path(__file__)), source=file_digest(file), rows=rows))
        print(file.name, len(rows), flush=True)


if __name__ == "__main__":
    run_all()
