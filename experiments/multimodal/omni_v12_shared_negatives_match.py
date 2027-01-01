"""Test goal dependence and transfer at fixed 16-command horizon."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_latent_arrow_match as prev
from . import omni_v12_shared_negatives_fit as fit
from .omni_v12_cache import file_digest, save_json

seq = prev.seq
read = prev.read
OUT = fit.OUT.parent / "shared_negatives_match"
WIDTH = prev.WIDTH
TESTS = prev.TESTS
SEEDS = fit.prior.SEEDS
model = fit.prior.model
evaluate = prev.evaluate


def load():
    plan = fit.OUT / "plan.json"
    p = read(plan)
    assert p["code"] == file_digest(Path(fit.__file__)) and p["task"] == file_digest(Path(fit.task.__file__))
    assert p["parent"] == file_digest(fit.prior.OUT / "plan.json")
    assert p["seeds"] == SEEDS and p["modes"] == fit.MODES
    heads = {}
    hashes = {}
    for s in SEEDS:
        for k in ["change"] + fit.MODES:
            root = fit.prior.OUT if k == "change" else fit.OUT
            key = f"{k}_{s}"
            meta = read(root / (key + ".json"))
            path = root / (key + ".pt")
            assert meta["sha"] == file_digest(path) and meta["plan"] == file_digest(root / "plan.json")
            obj = torch.load(path, map_location="cpu", weights_only=True)
            assert obj["plan"] == meta["plan"] and obj["seed"] == s and obj["mode"] == k
            net = model.Predict()
            net.load_state_dict(obj["state"], strict=True)
            hashes[key] = meta["sha"]
            heads[key] = ("change", net.eval().requires_grad_(False).cuda())
    return heads, hashes


@torch.inference_mode()
def paired(heads, lk):
    bank, sizes = fit.data.branch.scan("development")
    offset = 0
    for name, n in zip(fit.data.branch.s.TASKS, sizes, strict=True):
        dest = OUT / ("same_" + name + ".json")
        tic = time.monotonic()
        block = slice(offset, offset + n)
        offset += n
        if dest.exists():
            assert read(dest)["plan"] == lk
            continue
        scores = []
        cmd = bank["commands"][block, :, :4].flatten(2, 3)
        now = bank["context"][block, 1]
        goals = bank["goals"][block, :, 3]
        delta = (now.float()[:, None] - goals.float()).abs().mean((2, 3, 4))
        mask = (torch.arange(8, device="cuda")[None] < bank["axes"][block, None]).float()
        for i in range(0, n, WIDTH):
            s = slice(i, i + WIDTH)
            x = torch.cat([now[s, None], goals[s]], 1)
            result = []
            for _, net in heads.values():
                z = net.encoder(x.flatten(0, 1)).float().reshape(len(x), 5, -1)
                g = model.observed(z[:, 0:1].expand(-1, 4, -1), z[:, 1:], "change")
                prediction = net.forecast(z[:, 0], cmd[s], mask[s])
                result.append(g @ prediction.transpose(1, 2))
            score = torch.stack(result, 1)
            assert torch.isfinite(score).all()
            scores.extend(score.tolist())
        save_json(
            dest,
            dict(
                plan=lk,
                name=name,
                seconds=time.monotonic() - tic,
                ids=bank["index"][block].tolist(),
                scores=scores,
                delta=delta.tolist(),
            ),
        )
        print("same", name, n, flush=True)
    assert offset == len(bank["commands"])


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    models, hashes = load()
    groups = seq.files()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(prev.OUT / "plan.json"),
        evaluator=file_digest(Path(prev.__file__)),
        reader=file_digest(Path(seq.__file__)),
        seeds=SEEDS,
        weights=hashes,
        training=file_digest(fit.OUT / "plan.json"),
        data=file_digest(fit.data.branch.PLAN),
        groups=list(groups),
        width=WIDTH,
        tests=TESTS,
        criterion="Test all development histories with all four target images and the corresponding four 16-command sequences. No removal of ties or imperceptible transitions. Measure top one fractional credit and mean advantage of the correct image over other targets. Matched comparison of Shared vs. Mixed aggregated over all contexts and seeds. Check all 25 recording groups on the same choices, target, past, wrong and reversed image controls as latent_arrow_match, including a rerun of the original Change model.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    paired(models, lk)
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
        archive = read(source)
        opts = seq.options(n)
        assert archive["plan"] == read(prev.OUT / "plan.json")["parent"] and archive["group"] == name
        assert [r["id"] for r in archive["rows"]] == ids and [r["images"] for r in archive["rows"]] == hashes
        assert [r["choices"] for r in archive["rows"]] == opts.tolist()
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
