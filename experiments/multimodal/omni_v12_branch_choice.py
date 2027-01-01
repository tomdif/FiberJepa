"""Does the action follow the goal when past observations and commands are fixed?"""

import time
from pathlib import Path

import torch

from . import omni_v12_branch_direct as method
from . import omni_v12_sibling_data as data
from .omni_v12_cache import file_digest, save_json

OUT = data.OUT.parent / "branch_choice"
HORIZONS = [6, 1]
SPLIT = "development"
WIDTH = 32
read = data.read


@torch.inference_mode()
def predict(model, x, goals, last, mask, visible):
    n = len(x)
    prev, now = model.encoder(x.flatten(0, 1)).view(n, 2, -1).unbind(1)
    dst = model.encoder(goals.flatten(0, 1))
    before, cur, cmd, axes, avail = [v.repeat_interleave(4, dim=0) for v in (prev, now, last, mask, visible)]
    return model(before, cur, dst, cmd, axes, avail, "chord").reshape(n, 4, 4, 8)


def run():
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
        criterion="Nearest first four commands by raw MSE on active axes. Each target image is provided independently. Ties share credit and identical images remain in the denominator. Raw accuracy on 24-command targets is primary, four-command targets diagnostic. Also report accuracy after subtracting the group average prediction, command RMSE and change in MSE when replacing the requested image with each alternative in turn. This is an inverse diagnostic. No target action or identity enters the policy. No control claim. Pair uncertainty by unique starting image within each environment.",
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
