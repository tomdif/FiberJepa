"""Does the action follow the goal when past observations and commands are fixed?"""

import time
from pathlib import Path

import torch

from . import omni_v12_paired_direct as method
from . import omni_v12_sibling_data as data
from .omni_v12_cache import file_digest, save_json

OUT = data.OUT.parent / "paired_choice"
HORIZONS = [6, 1]
SPLIT = "reserved"
WIDTH = 32
read = data.read
from . import omni_v12_branch_choice as original

predict = original.predict


def run():
    global OUT
    seed = method.parse().seed
    OUT = OUT / str(seed)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    models, hashes = method.load()
    batch, sizes = data.scan(SPLIT)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        seed=seed,
        original=file_digest(Path(original.__file__)),
        data=file_digest(data.PLAN),
        fit=file_digest(method.FITS / "plan.json"),
        policy=file_digest(Path(method.policy.__file__)),
        reader=file_digest(Path(data.__file__)),
        direct=file_digest(Path(method.__file__)),
        code=file_digest(Path(__file__)),
        weights=hashes,
        split=SPLIT,
        horizons=HORIZONS,
        width=WIDTH,
        sizes=sizes,
        criterion="Nearest first four commands by raw MSE on active axes. Each target image is provided independently. Ties share credit and identical images remain in the denominator. Secondary to final image error, use 24-command targets, four-command targets diagnostic. Also report accuracy after subtracting the group average prediction, command RMSE and change in MSE when replacing the requested image with each alternative in turn. This is an inverse diagnostic. No target action or identity enters the policy. No control claim. Pair uncertainty by unique starting image within each environment.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    off = 0
    for key, n in zip(data.s.TASKS, sizes, strict=True):
        tic = time.monotonic()
        path = OUT / (key + ".json")
        if path.exists():
            assert read(path)["plan"] == lock
        else:
            rows = []
            for i in range(off, off + n, WIDTH):
                sel = slice(i, min(i + WIDTH, off + n))
                idx = batch["index"][sel].tolist()
                x = batch["context"][sel]
                last = batch["previous"][sel]
                axes = batch["axes"][sel]
                mask = (torch.arange(8, device=axes.device)[None] < axes[:, None]).float()
                valid = batch["visible"][sel, None]
                rr = [dict(i=q, axes=d, pred={}) for q, d in zip(idx, axes.tolist(), strict=True)]
                for h in HORIZONS:
                    g = batch["goals"][sel, :, h - 1]
                    targets = g.cpu().numpy()
                    pred = {
                        k: predict(net, x, g, last, mask, valid).cpu().numpy() for k, net in models.items()
                    }
                    for j, r in enumerate(rr):
                        r["pred"][str(h)] = dict(
                            images=[data.s.sha(t) for t in targets[j]],
                            actions={k: v[j, :, :, : r["axes"]].tolist() for k, v in pred.items()},
                        )
                rows += rr
            assert len(rows) == n
            save_json(path, dict(plan=lock, domain=key, rows=rows, seconds=time.monotonic() - tic))
            print(key, n, round(time.monotonic() - tic, 1), flush=True)
        off += n


if __name__ == "__main__":
    run()
