"""Measure reverse action recognition with no velocity or shared future context.

For each observed transition the later embedding and six anonymous action
blocks are the only inputs to the reverse model. The predecessor is used
only by the scorer. The forward-only predictions come from the frozen log.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_foundation_eval as f
from . import omni_v12_meet as policy
from . import omni_v12_motion_check as old
from . import omni_v12_predecessor_fit as fit
from . import omni_v12_recourse_eval as get
from . import omni_v12_unseen as transfer
from .omni_v12_cache import file_digest, save_json

OUT = fit.OUT.parent / "reverse_match"


def stream(t):
    if t in old.DOMAINS:
        file = old.ROOT / f"results/multimodal/omni_v12/full_windows/{t}.json"
        assert file_digest(file) == f.read(old.OUT / "plan.json")["files"][t]
        data = old.ROOT / f"scratch/v12_full_windows/{t}.npz"
        assert file_digest(data) == f.read(file)["sha"]
        with np.load(data, allow_pickle=False) as a:
            for i, (x, u, e) in enumerate(zip(a["rgb"], a["commands"], a["episode"], strict=True)):
                if t.startswith("droid") and e < 68:
                    continue
                yield old.OUT / t / f"case_{i:03}.json", x, u, int(e)
    elif t == "external":
        for i, pair in enumerate(old.study.real_sources()):
            x, u, _ = old.study.recording(*pair, i)
            yield old.study.OUT / "droid" / f"case_{i:03}.json", x, u, i
    else:
        reg = f.read(transfer.OUT / "plan.json")["registry"][t]
        assert file_digest(transfer.datafile(t)) == reg["input"]
        x, u = transfer.get_data(t, reg)
        for i, (frames, cmd) in enumerate(zip(x, u, strict=True)):
            rgb = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in frames])
            yield transfer.OUT / t / f"case_{i:03}.json", rgb, cmd, reg["ids"][i]


def evaluate(z, u, order, models):
    d = u.shape[-1]
    mask = z.new_zeros((36, 8))
    mask[:, :d] = 1.0
    earlier = z[4:10]
    later = z[5:11]
    cmd = F.pad(u[4:], (0, 8 - d))[order].reshape(36, 4, 8)
    end = later.repeat_interleave(6, 0).contiguous()
    zeros = torch.zeros_like(end)

    def run(model, u):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = policy.reverse.step(model, end, zeros, u, mask)
        return (pred.reshape(6, 6, *earlier.shape[1:]) - earlier[:, None]).square().mean((-1, -2))

    scores = {"naive": run(models["naive"], cmd)}
    for k, model in models.items():
        if k == "naive":
            continue
        scores[k] = run(model, cmd)
        scores[k + "_opposite"] = run(model, -cmd)
    assert all(v.isfinite().all() for v in scores.values())
    return dict(
        copy=(later - earlier).square().mean((-1, -2)).tolist(),
        values={k: v.tolist() for k, v in scores.items()},
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.17)
    f.seed(8435)
    net, ssl = get.load()
    models = {"naive": net.world}
    weights = {}
    parent = fit.OUT / "plan.json"
    assert f.read(parent)["model"] == get.WEIGHT and f.read(parent)["code"] == file_digest(Path(fit.__file__))
    for s in fit.SEEDS:
        info = f.read(fit.OUT / f"seed_{s}.json")
        path = fit.ROOT / f"seed_{s}.pt"
        assert info["plan"] == file_digest(parent) and file_digest(path) == info["sha"]
        models[str(s)] = policy.install(net.world, path, info["plan"], s)
        weights[str(s)] = info["sha"]
    OUT.mkdir(exist_ok=True, parents=True)
    tasks = [*old.DOMAINS, "external", *transfer.FILES]
    counts = [128, 128, 127, 128, 31, 31, 16] + [150] * 5
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        training=file_digest(parent),
        models=weights,
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                meet=policy,
                predecessor=policy.reverse,
                motion_check=old,
                motion_match=old.study,
                unseen=transfer,
                predecessor_fit=fit,
                recourse_eval=get,
            ).items()
        },
        sources=[file_digest(m.OUT / "plan.json") for m in (old, old.study, transfer)],
        tasks=tasks,
        counts=counts,
        criterion="Compare cold reverse to copying, reversed inputs under original forward weights and opposite commands. Primary score uses the same 65 percent forward and 35 percent reverse weights as the controller for all queries. Six candidates permuted separately. Count all paired regressions. Compare every fit across familiar and unfamiliar sources. Panels reused from earlier diagnostics. No retraining or switch. Analyze only after all groups finish.",
    )
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for t, n in zip(tasks, counts, strict=True):
        result = OUT / (t + ".json")
        if result.exists():
            assert f.read(result)["plan"] == lock
            continue
        tic = time.monotonic()
        rows = []
        for ref, x, act, e in stream(t):
            item = f.read(ref)
            assert (
                item["images"] == f.sha(x)
                and item["actions"] == act.tolist()
                and e == item.get("episode", item["i"])
            )
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(x))[1]).float()
            controls = torch.as_tensor(act, device=z.device, dtype=torch.float32).clamp(-1.0, 1.0)
            ordered = torch.as_tensor(item["order"], device=z.device, dtype=torch.long)
            metrics = evaluate(z, controls, ordered, models)
            rows.append(dict(i=item["i"], episode=e, source=file_digest(ref), **metrics))
        assert len(rows) == n
        save_json(result, dict(plan=lock, t=t, rows=rows, seconds=time.monotonic() - tic))
        print(t, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
