"""Add visual motion to the prediction targets of the same pooled network.

Matched ablation on paired 19-dimensional latent motion, five-dimensional
image motion, and their concatenation. The latent run already exists. All
learned variants use the same candidate-wise action Gram matrix encoder.
"""

import time
from pathlib import Path

import torch

from . import omni_v12_motion_train as trainer
from .omni_v12_cache import file_digest, save_json

OUT = trainer.OUT / "target_fit"
REPRESENTATIONS = {"image": ["optical"], "joint": [*trainer.FEATURES, "optical"]}


def samples(features, record):
    u, z = trainer.pack(record["actions"], record["features"])
    flow = torch.as_tensor(record["features"]["optical"], dtype=torch.float32)
    assert flow.shape == (10, 5) and flow.isfinite().all()
    return u, torch.cat([z, flow], 1) if features == REPRESENTATIONS["joint"] else flow


def source(records, features):
    streams = []
    for item in records:
        t = item["file"]
        p = trainer.TRAIN / f"{t}.json"
        assert file_digest(p) == item["sha"]
        raw = trainer.read(p)["rows"]
        assert item["count"] == len(raw)
        loaded = [samples(features, x) for x in raw]
        if t == "droid2":
            streams[-1].extend(loaded)
        else:
            streams.append(loaded)
    assert [len(x) for x in streams] == [384, 384, 384, 384, 536]
    return [trainer.batches(x) for x in streams]


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    parent = trainer.ROOT / "plan.json"
    spec = trainer.read(parent)
    _, records = trainer.training()
    assert spec["code"] == file_digest(Path(trainer.__file__)) and spec["head"] == file_digest(
        Path(trainer.h.__file__)
    )
    assert records == spec["inputs"] and spec["features"] == trainer.FEATURES
    assert (
        spec["model"] == trainer.MODEL and trainer.STEPS == spec["steps"] and trainer.BATCH == spec["batch"]
    )
    check = trainer.OUT / "predecessor_inputs/input_check.json"
    assert all(max(r["maximum"].values()) == 0.0 for r in trainer.read(check)["results"].values())
    meta = dict(
        model=trainer.MODEL,
        code=file_digest(Path(__file__)),
        parent=file_digest(parent),
        replay=file_digest(check),
        targets=REPRESENTATIONS,
        seeds=trainer.SEEDS,
        criterion="New target ablations on the exact prior training data. Four previous command-motion pairs, no task names or gripper assumptions. Three matched fits each. No evaluation examples are read while fitting. Compare latent, optical and joint motion targets under the same earlier twofold reliability rule. All previous panels are exploratory here. Report every model, paired regressions, shifted and magnitude-only controls, and preserve the base policy.",
    )
    if path.exists():
        assert meta == trainer.read(path)
    else:
        save_json(path, meta)
    lock = file_digest(path)
    for name, features in REPRESENTATIONS.items():
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        data = source(records, features)
        for s in trainer.SEEDS:
            ck = folder / f"seed_{s}.pt"
            out = ck.with_suffix(".json")
            if out.exists():
                assert trainer.read(out)["plan"] == lock and trainer.read(out)["sha"] == file_digest(ck)
                continue
            assert not ck.exists()
            tic = time.monotonic()
            model, trace = trainer.fit(data, s)
            seconds = time.monotonic() - tic
            tmp = ck.with_suffix(".pt.partial")
            torch.save(dict(plan=lock, seed=s, features=features, state=model.state_dict()), tmp)
            tmp.rename(ck)
            save_json(
                out,
                dict(
                    plan=lock,
                    name=name,
                    sha=file_digest(ck),
                    seed=s,
                    params=sum(p.numel() for p in model.parameters()),
                    seconds=seconds,
                    trace=trace,
                ),
            )
            print(name, s, round(seconds, 2), trace[-1], flush=True)


if __name__ == "__main__":
    run()
