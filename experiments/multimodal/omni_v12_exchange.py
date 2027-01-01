"""Exchange observations and recent controls separately on fixed recordings."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_triview_eval as original
from .omni_v12_cache import file_digest, save_json

OUT = original.OUT.parent / "exchange"
read = original.read
method = original.method
WIDTH = original.WIDTH
NAMES = original.NAMES


def swaps(head, k, z, u, mask):
    # All pairs are disjoint, including across microbatches.
    _, a, b, _, _, g = z.unbind(1)
    n = len(g)
    assert n % 2 == 0

    def swap(x):
        return x.reshape(n // 2, 2, *x.shape[1:]).flip(1).reshape_as(x)

    def run(l, r, w, v):
        return head(l, r, w, v, mask, b.new_ones(n, 1), k)

    return dict(
        exact=run(a, b, g, u),
        other=run(swap(a), swap(b), swap(g), u),
        goal=run(a, b, swap(g), u),
        same=run(a, b, b, u),
        static=run(b, b, g, u),
        constant=run(b, b, b, u),
        prior=run(a, b, g, swap(u)),
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.09)
    cv2.setNumThreads(1)
    models, weights = method.load()
    other, ids = method.reference.reference.load()
    models.update(other)
    weights.update(ids)
    groups = original.sources()
    path = original.OUT / "plan.json"
    p = read(path)
    assert (
        p["code"] == file_digest(Path(original.__file__))
        and p["models"] == weights
        and p["registry"] == groups
    )
    book = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(path),
        names=NAMES,
        width=WIDTH,
        keys=list(groups),
        criterion="Diagnostic after the held recording study. Keep each previous command fixed and exchange the three images between adjacent recordings. Contrast with swapping only the goal, using current image as goal, using identical previous and current images, repeating the current image three times, and exchanging only the command history. Same exact action predictions as the parent within numeric tolerance. Primary is Innovation exact minus all images swapped at the same action history on DROID, LIBERO and CRIA. Show every other fixed fit and all panels. Aggregate squared errors over cameras before bootstrapping disjoint recording pairs. One temporal window. No new fitting or policy selection.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "plan.json"
    if dest.exists():
        assert read(dest) == book
    else:
        save_json(dest, book)
    lock = file_digest(dest)
    print("sealed", lock, flush=True)
    for key, spec in groups.items():
        file = OUT / (key + ".json")
        if file.exists():
            assert read(file)["plan"] == lock
            continue
        tic = time.monotonic()
        before = original.OUT / (key + ".json")
        old = read(before)
        assert old["plan"] == file_digest(path)
        x, u = original.get(key, spec)
        n, d = len(u), u.shape[-1]
        assert n % 2 == 0 and n == len(old["rows"]) and WIDTH % 2 == 0
        rows = []
        for i in range(0, n, WIDTH):
            rgb = np.stack([method.resize(r) for r in x[i : i + WIDTH]])
            obs = torch.from_numpy(rgb[:, [1, 3, 4, 5, 9, 10]].copy().reshape(-1, 112, 112, 3)).cuda()
            previous = torch.from_numpy(u[i : i + WIDTH, 3:5].copy()).cuda().float().clamp(-1, 1)
            previous = torch.nn.functional.pad(previous, (0, 8 - d))
            mask = previous.new_zeros(len(rgb), 8)
            mask[:, :d] = 1.0
            results = {}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for name in NAMES:
                    head = models[name]
                    z = head.encoder(obs).float().reshape(len(rgb), 6, -1)
                    guess = swaps(head, name, z, previous[:, 0], mask)
                    results[name] = {s: p[:, :, :d].cpu().numpy() for s, p in guess.items()}
            for r, a in enumerate(rgb):
                q = i + r
                ref = old["rows"][q]
                assert ref["img"] == original.more.held.f.sha(a) and ref["id"] == spec["ids"][q]
                np.testing.assert_array_equal(u[q, 3:6], ref["raw"])
                rows.append(
                    dict(
                        i=q,
                        donor=q ^ 1,
                        id=ref["id"],
                        pred={k: {s: v[r].tolist() for s, v in res.items()} for k, res in results.items()},
                    )
                )
        save_json(
            file,
            dict(name=key, plan=lock, parent=file_digest(before), rows=rows, seconds=time.monotonic() - tic),
        )
        print(key, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
