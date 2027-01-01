"""Rerun fixed weights without assigning motion to identical visual pairs."""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_common_latent as binding
from . import omni_v12_orders_match as orders
from . import omni_v12_shared_negatives_match as shared
from .omni_v12_cache import file_digest, save_json

OUT = orders.OUT.parent / "identical"
read = orders.read


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.13)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name, job, source in [
        ("shared", shared, shared.fit.data.branch),
        ("orders", orders, orders.fit.sample),
    ]:
        heads, weights = job.load()
        folder = OUT / name
        folder.mkdir(exist_ok=True, parents=True)
        parent = job.OUT / "plan.json"
        assert weights == read(parent)["weights"] and file_digest(source.PLAN) == read(parent)["data"]
        path = folder / "plan.json"
        spec = dict(
            code=file_digest(Path(__file__)),
            bind=file_digest(Path(binding.__file__)),
            reader=file_digest(Path(source.__file__)),
            parent=file_digest(parent),
            weights=weights,
            criterion="All development cases and the same GPU batching with the original archived weights and commands. Recompute raw predictions and reindex identical target images onto the first occurrence of exactly those pixels in each 5-image row, starting with the initial frame. No goal or action label, similarity threshold or outcome used. No network update.",
        )
        if path.exists():
            assert read(path) == spec
        else:
            save_json(path, spec)
        lock = file_digest(path)
        bank, sizes = source.scan("development")
        offset = 0
        for task, n in zip(source.s.TASKS, sizes, strict=True):
            s = slice(offset, offset + n)
            offset += n
            orig = job.OUT / f"same_{task}.json"
            dst = folder / (task + ".json")
            ref = read(orig)
            assert ref["plan"] == spec["parent"] and ref["ids"] == bank["index"][s].tolist()
            if dst.exists():
                assert read(dst)["plan"] == lock
                continue
            cmd = bank["commands"][s, :, :4].flatten(2, 3)
            now = bank["context"][s, 1]
            goals = bank["goals"][s, :, 3]
            mask = (torch.arange(8, device="cuda")[None] < bank["axes"][s, None]).float()
            corrected = []
            raw = []
            maps = []
            for i in range(0, n, job.WIDTH):
                k = slice(i, i + job.WIDTH)
                x = torch.cat([now[k, None], goals[k]], 1)
                rows = binding.representatives(x)
                maps.extend(rows.tolist())
                a = []
                b = []
                for _, net in heads.values():
                    z = net.encoder(x.flatten(0, 1)).float().reshape(len(x), 5, -1)
                    p = net.forecast(z[:, 0], cmd[k], mask[k])
                    for cur, lst in ((z, a), (binding.bind(z, rows), b)):
                        g = job.model.observed(cur[:, 0:1].expand(-1, 4, -1), cur[:, 1:], "change")
                        lst.append(g @ p.transpose(1, 2))
                raw.extend(torch.stack(a, 1).tolist())
                corrected.extend(torch.stack(b, 1).tolist())
            drift = float(np.max(np.abs(np.asarray(raw) - np.asarray(ref["scores"]))))
            save_json(dst, dict(plan=lock, ref=file_digest(orig), scores=corrected, rows=maps, drift=drift))
            print(name, task, n, drift, flush=True)
        del bank, heads


if __name__ == "__main__":
    run()
