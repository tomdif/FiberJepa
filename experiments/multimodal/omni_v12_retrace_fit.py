"""Fit spatial reversal and early-action predictors on training-only resets."""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_retrace as data
from . import omni_v12_retrace_model as model
from .omni_v12_cache import file_digest, save_json

OUT = data.ROOT.parent / "retrace_fit"
read = data.read
SEEDS = [42, 3072, 3073]
STEPS = 1000
PER = 16
BOUNDARY = 768


def tensors():
    book = read(data.data.PLAN)
    lk = file_digest(data.ROOT / "plan_0.json")
    p = read(data.ROOT / "plan_0.json")
    assert p["code"] == file_digest(Path(data.__file__)) and p["original"] == file_digest(data.data.PLAN)
    assert p["collector"] == file_digest(Path(data.s.__file__))
    assert all(file_digest(data.ROOT / f"plan_{i}.json") == lk for i in range(data.WORKERS))
    assert len(list(data.ROOT.glob("*_train_*.json"))) == 256
    train = []
    test = []
    manifest = {}
    seen = set()
    parts = {}
    for t in data.s.TASKS:
        a = []
        b = []
        for lo in range(0, 1024, 16):
            name = f"{t}_train_{lo:04}"
            file = data.ROOT / (name + ".json")
            d = read(file)
            parts[file.name] = file_digest(file)
            assert d["plan"] == lk and d["domain"] == t and d["lo"] == lo
            assert d["original"] == book["parts"][file.name]
            truth = {r["i"]: r for r in read(data.s.OUT / file.name)["rows"]}
            assert [r["i"] for r in d["rows"]] == [
                i for i in range(lo, lo + 16) if i in book["ids"]["train"][t]
            ]
            bundle = data.CACHE / (name + ".npz")
            assert d["sha"] == file_digest(bundle)
            keep = [r for r in d["rows"] if "reject" not in r]
            with np.load(bundle, allow_pickle=False) as z:
                pack = {k: z[k] for k in z.files}
            if not keep:
                assert not pack
                continue
            assert [r["i"] for r in keep] == pack["index"].tolist()
            for j, r in enumerate(keep):
                i = r["i"]
                x = pack["context"][j]
                g = pack["goals"][j]
                assert r["context"] == data.s.sha(x) == truth[i]["context"]
                assert r["current"] == data.s.sha(x[-1]) == truth[i]["current"]
                assert r["goals"] == data.s.sha(g) and data.paired(g)
                assert r["current"] not in seen
                seen.add(r["current"])
                (a if i < BOUNDARY else b).append((i, x[-1].copy(), model.targets(g)))
        manifest[t] = [[v[0] for v in bucket] for bucket in (a, b)]
        for bucket, dest in [(a, train), (b, test)]:
            dest.append(tuple(torch.from_numpy(np.stack([r[j] for r in bucket])).cuda() for j in [1, 2]))
        print(t, len(a), len(b), flush=True)
    return train, test, manifest, lk, parts


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    train, test, ids, lk, parts = tensors()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        net=file_digest(Path(model.__file__)),
        parent=lk,
        parts=parts,
        ids=ids,
        boundary=BOUNDARY,
        steps=STEPS,
        per=PER,
        seeds=SEEDS,
        criterion="Train one shared map from RGB alone. Restrict to original training starts below index 768, equal draws over all four domains. Use all remaining training images only for spatial diagnosis, with no checkpoint selection. Each target is the contrast of squared change after coasting versus opposite commands, relative to a simultaneous all-zero control. Average the two polarities. Predict the distribution of earlier sensitivity as a second output. On held-out images, compare spatial contrast error to the best constant for each image, removing the residual mean for every method. Compare to shifting half an image vertically. Also compare early sensitivity against a shifted version. Keep static views. A positive test of the map cannot promote a policy. Same controller for any subsequent tests.",
    )
    plan = OUT / "plan.json"
    if plan.exists():
        assert read(plan) == spec
    else:
        save_json(plan, spec)
    h = file_digest(plan)
    print("sealed", h, flush=True)
    for seed in SEEDS:
        file = OUT / f"seed_{seed}.pt"
        meta = file.with_suffix(".json")
        if meta.exists():
            assert read(meta)["plan"] == h and file_digest(file) == read(meta)["sha"]
            continue
        assert not file.exists()
        torch.manual_seed(seed)
        core = model.Net().cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(core.parameters(), lr=0.001, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00005)
        gen = torch.Generator(device="cuda").manual_seed(130000 + seed)
        draws = []
        trace = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        tic = time.monotonic()
        for tick in range(1, STEPS + 1):
            ii = [torch.randint(len(item[0]), (PER,), device="cuda", generator=gen) for item in train]
            draws.append(torch.stack(ii))
            x, y = [torch.cat([item[j][k] for k, item in zip(ii, train, strict=True)]) for j in [0, 1]]
            opt.zero_grad(set_to_none=True)
            score = model.assess(core(x), y).mean(0)
            loss = score[0] + 0.20 * score[4]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            if tick == 1 or tick % 200 == 0:
                trace.append([tick, float(loss.detach()), *score.detach().tolist()])
                print(seed, tick, round(trace[-1][1], 5), round(time.monotonic() - tic, 1), flush=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - tic
        draw_hash = data.s.sha(torch.stack(draws).cpu().numpy().astype("<i8"))
        core.eval()
        scores = {}
        with torch.inference_mode():
            for t, (x, y) in zip(data.s.TASKS, test, strict=True):
                z = torch.cat([core(chunk) for chunk in x.split(64)])
                scores[t] = model.assess(z, y).tolist()
        tmp = file.with_suffix(".part.pt")
        torch.save(dict(seed=seed, plan=h, state=core.state_dict()), tmp)
        tmp.rename(file)
        save_json(
            meta,
            dict(
                seed=seed,
                plan=h,
                sha=file_digest(file),
                params=sum(w.numel() for w in core.parameters()),
                peak=torch.cuda.max_memory_allocated(),
                seconds=elapsed,
                trace=trace,
                scores=scores,
                draws=draw_hash,
            ),
        )
        print("verified", seed, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    run()
