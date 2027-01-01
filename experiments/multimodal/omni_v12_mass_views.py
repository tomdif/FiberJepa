"""Test the two locked models on matched recording panels with and without history."""

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_activity_views as source
from . import omni_v12_mass_fit as fit
from .omni_v12_cache import file_digest, save_json

ref = source.ref
read = source.read
OUT = source.OUT.parent / "mass_views"


def load():
    path = fit.OUT / "plan.json"
    plan = read(path)
    lk = file_digest(path)
    assert plan["code"] == file_digest(Path(fit.__file__)) and plan["net"] == file_digest(
        Path(fit.model.__file__)
    )
    assert plan["seeds"] == fit.SEEDS and plan["modes"] == fit.model.MODES
    models = {}
    weights = {}
    for seed in fit.SEEDS:
        records = []
        for mode in fit.model.MODES:
            key = f"{mode}_{seed}"
            c = fit.OUT / (key + ".pt")
            r = read(c.with_suffix(".json"))
            assert r["plan"] == lk and r["sha"] == file_digest(c)
            obj = torch.load(c, map_location="cpu", weights_only=True)
            assert obj["plan"] == lk and obj["mode"] == mode and obj["seed"] == seed
            records.append(r)
            model = fit.model.Net(mode)
            model.load_state_dict(obj["state"], strict=True)
            models[key] = model.eval().requires_grad_(False).cuda()
            weights[key] = r["sha"]
        for k in ("initial", "sampling", "history"):
            assert records[0][k] == records[1][k]
    return models, weights


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.10)
    cv2.setNumThreads(1)
    models, weights = load()
    sources = ref.sources()
    parent = source.OUT / "plan.json"
    assert read(parent)["registry"] == sources
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        source=file_digest(Path(source.__file__)),
        parent=file_digest(parent),
        data=file_digest(fit.OUT / "plan.json"),
        weights=weights,
        registry=sources,
        criterion="Predict the same eight-command visible changes as before. All three seed pairs and no selection. Test actual previous image at a lag of eight commands or no image. Primary comparison is Carry against .75 past plus .25 edge with history. Compare to past alone and the same network without the explicit prior. With no history compare to edges. Group camera views per recording, no new fitting. Preserve no-history test with identical duplicated inputs. Secondary check at 24 commands. Measured change is observational. No claim of controlling any device.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    for name, info in sources.items():
        f = OUT / (name + ".json")
        if f.exists():
            assert read(f)["plan"] == lk
            continue
        tic = time.monotonic()
        x, _ = ref.get(name, info)
        old = read(source.OUT / (name + ".json"))
        assert old["plan"] == spec["parent"]
        obs = []
        for i in range(0, len(x), 24):
            batch = np.stack([ref.method.resize(y) for y in x[i : i + 24]])
            for j, r in enumerate(batch):
                prev = old["rows"][i + j]
                assert prev["img"] == ref.more.held.f.sha(r) and all(
                    prev[k] == v for k, v in source.fields(r).items()
                )
            now = torch.from_numpy(batch[:, 4].copy()).cuda()
            earlier = torch.from_numpy(batch[:, 2].copy()).cuda()
            cur = now.repeat(2, 1, 1, 1)
            past = torch.cat([earlier, now], 0)
            valid = cur.new_ones((len(cur), 1), dtype=torch.float32)
            valid[len(now) :] = 0
            v = torch.stack([net(cur, past, valid) for net in models.values()], 1)
            assert torch.isfinite(v).all() and torch.allclose(
                v.sum(-1), torch.ones_like(v[:, :, 0]), atol=1.0e-5, rtol=0.0
            )
            obs.append(torch.stack(v.chunk(2, dim=0), dim=1).cpu())
        pred = torch.cat(obs).contiguous().numpy().astype("<f4")
        assert pred.shape == (len(x), 2, 6, 256)
        save_json(
            f,
            dict(
                name=name,
                plan=lk,
                ref=file_digest(source.OUT / (name + ".json")),
                shape=pred.shape,
                pred=base64.b64encode(pred.tobytes()).decode("ascii"),
                seconds=time.monotonic() - tic,
            ),
        )
        print(name, len(x), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
