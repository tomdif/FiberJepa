"""Score all goals against the same matched commands with two latent objectives."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_latent_arrow_fit as fit
from . import omni_v12_sequence_eval as seq
from .omni_v12_cache import file_digest, save_json

read = seq.f.read
OUT = seq.OUT.parent / "latent_arrow_match"
WIDTH = 24
TESTS = ["goal", "backwards", "past", "other"]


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
            model = fit.model.Predict()
            model.load_state_dict(obj["state"], strict=True)
            models[key] = (mode, model.eval().requires_grad_(False).cuda())
            weights[key] = r["sha"]
        for k in ("initial", "sampling", "histogram"):
            assert records[0][k] == records[1][k]
    return models, weights


def evaluate(model, mode, images, mismatch, u, mask):
    n = len(images)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        past, now, goal, other = (
            model.encoder(torch.cat([images, mismatch[:, None]], 1).flatten(0, 1))
            .float()
            .reshape(n, 4, -1)
            .unbind(1)
        )
        prediction = model.forecast(now, u, mask)
        backwards = model.forecast(goal, u, mask)
    targets = [
        (prediction, now, goal),
        (backwards, goal, now),
        (prediction, now, past),
        (prediction, now, other),
    ]
    return torch.stack(
        [fit.model.latent_scores(p, fit.model.observed(z, g, mode)) for p, z, g in targets], dim=1
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    cv2.setNumThreads(1)
    models, hashes = load()
    groups = seq.files()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(seq.OUT / "plan.json"),
        reader=file_digest(Path(seq.__file__)),
        seeds=fit.SEEDS,
        weights=hashes,
        training=file_digest(fit.OUT / "plan.json"),
        groups=list(groups),
        width=WIDTH,
        tests=TESTS,
        criterion="Compare the visual effect against the endpoint at command 16 on the same 25 panels and six candidates as sequence_eval. Counterfactual scores use the two endpoints in opposite order, the equally distant past, or an unrelated goal from the next episode in the same panel. No command history or intervening observations. Report earlier and later panels separately. Six models trained from scratch on the same nine sources. No seed or checkpoint selection. Average cameras within each recording. Compare to the frozen historical model, whose forecasts can use four observed transitions. Tie credit is fractional. Measure all panels before analysis.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    for name, info in groups.items():
        dest = OUT / (name + ".json")
        if dest.exists():
            assert read(dest)["plan"] == lk
            continue
        tic = time.monotonic()
        x, u, ids, hashes = seq.get(*info)
        n = len(ids)
        d = u.shape[-1]
        source = seq.OUT / (name + ".json")
        prev = read(source)
        opts = seq.options(n)
        assert prev["plan"] == spec["parent"] and prev["group"] == name
        assert [r["id"] for r in prev["rows"]] == ids and [r["images"] for r in prev["rows"]] == hashes
        assert [r["choices"] for r in prev["rows"]] == opts.tolist()
        for i, rgb in enumerate(x):
            assert (
                seq.f.sha(np.stack([cv2.resize(y, (224, 224), interpolation=cv2.INTER_LINEAR) for y in rgb]))
                == hashes[i]
            )
        images = np.stack(
            [[cv2.resize(f, (112, 112), interpolation=cv2.INTER_LINEAR) for f in rgb[[0, 4, 8]]] for rgb in x]
        )
        y = torch.from_numpy(images).cuda()
        raw = u[:, 4:8].reshape(n, 16, d)
        cmd = torch.from_numpy(raw).float().clamp(-1, 1).cuda()
        cmd = torch.nn.functional.pad(cmd, (0, 8 - d))
        mask = cmd.new_zeros(n, 8)
        mask[:, :d] = 1.0
        options = torch.tensor(opts, device=cmd.device)
        result = []
        for i in range(0, n, WIDTH):
            idx = torch.arange(i, min(i + WIDTH, n), device=cmd.device)
            block = torch.stack(
                [
                    evaluate(model, mode, y[idx], y[(idx + 1) % n, 2], cmd[options[idx]], mask[idx])
                    for mode, model in models.values()
                ],
                1,
            )
            assert torch.isfinite(block).all() and block.abs().max() <= 1.0001
            result.extend(block.tolist())
        save_json(
            dest,
            dict(
                plan=lk,
                name=name,
                ref=file_digest(source),
                scores=result,
                cmd=raw.tolist(),
                seconds=time.monotonic() - tic,
            ),
        )
        print(name, n, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
