"""Check spatially separate views with the nine-source model and fixed forecasts."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_energy_mixture as model
from . import omni_v12_triview_eval as ref
from .omni_v12_cache import file_digest, save_json

OUT = ref.OUT.parent / "energy_views"
read = ref.read
repeat = model.repeat
BATCH = ref.WIDTH


def batch(heads, rgb, cmd, mask):
    net = heads["chord"]
    n = len(rgb)
    raw = torch.from_numpy(rgb[:, [1, 3, 4, 5, 9, 10]].copy().reshape(-1, 112, 112, 3)).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        past, a, b, c, d, e = net.encoder(raw).float().reshape(n, 6, -1).unbind(1)
        items = {}
        yes = b.new_ones((n, 1))
        no = b.new_zeros((n, 1))
        for case, x, y, g, index, valid in [
            ("long", a, b, e, 0, yes),
            ("empty", a, b, e, 0, no),
            ("short", b, c, d, 1, yes),
            ("backwards", b, c, past, 1, yes),
        ]:
            items[case] = model.predict(heads, x, y, g, cmd[:, index], mask, valid)
    result = {}
    for case, (point, learned, naive, width) in items.items():
        target = cmd[:, 1 if case in ("long", "empty") else 2]
        scores = torch.cat([model.scores(point, u, target, mask) for u in (learned, naive)], 1)
        assert torch.isfinite(scores).all()
        assert torch.allclose(point, learned.mean(1), atol=4.0e-7, rtol=0.0) and torch.allclose(
            point, naive.mean(1), atol=4.0e-7, rtol=0.0
        )
        result[case] = tuple(x.cpu().numpy() for x in (point, learned, naive, width, scores))
    return result


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    banks = {}
    versions = {}
    for seed in repeat.SEEDS:
        banks[seed], versions[str(seed)] = repeat.load(seed)
    old = ref.OUT / "plan.json"
    reg = ref.sources()
    assert read(old)["registry"] == reg and read(old)["code"] == file_digest(Path(ref.__file__))
    spec = dict(
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                triview_eval=ref,
                energy_mixture=model,
                energy_repeat=repeat,
                energy_center=model.center,
                energy_policy=repeat.actor,
                energy=repeat.actor.model,
            ).items()
        },
        weights=versions,
        models=file_digest(repeat.OUT / "plan.json"),
        parent=file_digest(old),
        registry=reg,
        width=BATCH,
        criterion="All three original nine-source Chord seeds with independently fitted heads. Keep the compact deterministic command untouched. Compare its point score to projected energy, a half point and half projected distribution, and equal mixtures using the existing history-only prior for spread. Primary comparison is the half mixture versus its prior-based counterpart with history at horizon 24. Also check no history and a 16-command target compared with equally far in the past. Pair cameras, seeds and all conditions per recording. Freeze all before scores. This is a disjoint check from the distribution pilots on panels previously used for other models. No physical execution.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    print("sealed", lk, flush=True)
    for name, bundle in reg.items():
        file = OUT / (name + ".json")
        if file.exists():
            assert read(file)["plan"] == lk
            continue
        tic = time.monotonic()
        x, u = ref.get(name, bundle)
        n = len(x)
        d = u.shape[-1]
        assert x.shape[:2] == (n, 11) and u.shape == (n, 10, 4, d) and np.isfinite(u).all()
        rows = []
        for i in range(0, n, BATCH):
            rgb = np.stack([ref.method.resize(v) for v in x[i : i + BATCH]])
            cmd = torch.from_numpy(u[i : i + BATCH, 3:6].copy()).cuda().float().clamp(-1, 1)
            cmd = torch.nn.functional.pad(cmd, (0, 8 - d))
            mask = cmd.new_zeros(len(rgb), 8)
            mask[:, :d] = 1.0
            outputs = {str(seed): batch(heads, rgb, cmd, mask) for seed, heads in banks.items()}
            for j, img in enumerate(rgb):
                details = {}
                for seed, vals in outputs.items():
                    details[seed] = {
                        k: dict(
                            point=a[j, :, :d].tolist(),
                            paths=b[j, :, :, :d].tolist(),
                            prior=c[j, :, :, :d].tolist(),
                            scale=w[j, :, :d].tolist(),
                            scores=s[j].tolist(),
                        )
                        for k, (a, b, c, w, s) in vals.items()
                    }
                r = i + j
                rows.append(
                    dict(
                        id=bundle["ids"][r],
                        i=r,
                        img=ref.more.held.f.sha(img),
                        raw=u[r, 3:6].tolist(),
                        out=details,
                    )
                )
        save_json(file, dict(plan=lk, name=name, rows=rows, seconds=time.monotonic() - tic))
        print(name, n, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
