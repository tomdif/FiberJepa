"""Compare visual scores using the exact same already simulated paths.

No actions are executed here. The predictions never receive a simulator grade.
After scoring, read the fixed counterfactual table for a validation diagnostic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.data import Archive
from fiber.shared.interface import images, sha256
from fiber.shared.tracker import load

from .data import check
from .develop import starts
from .pairs import save
from .routes import OUT


def scores(net, inputs, goals, plan):
    device = plan.device
    view = net.lens.read(*[torch.as_tensor(images(v), device=device) for v in (inputs, goals)])
    preds = net.lens.forecast(view, plan.new_zeros((len(plan), 5, 5)), plan)
    effect = net.lens.cost(view, preds)
    drift = (plan - plan[:, :1]).square().mean((-2, -1))
    effort = 0.001 * plan.square().mean((-2, -1))
    score = drift + effort + view.active[:, None] * effect
    return dict(score=score, effect=effect, predictions=preds, strength=view.active, mass=view.mass)


@torch.inference_mode()
def run(model, source, device, out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    net, meta = load(model)
    net.eval().to(device)
    folder = out / model.stem
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(source, allow_pickle=False) as raw:
        bank = raw["bank"]
        check(bank.shape == (64, 41, 25, 5), "Unexpected candidate pool")
        check(
            sha256(Path("models/shared") / (source.parent.name + ".pt"))
            == raw["ckpt"].tobytes().hex(),
            "Original model",
        )
        with Archive("pusht") as db:
            rows = starts(db)
            check(np.array_equal(rows, raw["rows"]), "Different validation starts")
            result = scores(
                net, db.frames(rows), db.frames(rows + 25), torch.from_numpy(bank).to(device)
            )
        final = {k: v.cpu().numpy() for k, v in result.items()}
        check(all(np.isfinite(x).all() for x in final.values()), "Score")
        save(
            folder / "rank.npz",
            dict(
                **final,
                ckpt=np.frombuffer(bytes.fromhex(meta["ckpt"]), dtype=np.uint8),
                source=np.frombuffer(bytes.fromhex(sha256(source)), dtype=np.uint8),
            ),
        )
        hit = raw["first"] > 0
        for name, values in (
            ("original", raw["scores"]),
            ("local", final["score"]),
            ("effect", final["effect"]),
        ):
            which = values.argmin(1)
            correct = hit[np.arange(len(hit)), which]
            print(
                name,
                "success",
                correct.sum(),
                "misses",
                np.flatnonzero(~correct).tolist(),
                flush=True,
            )
        print("base", hit[:, 0].sum(), "upper", hit.any(1).sum())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--source", type=Path, default=OUT / "shared_full_0/paths.npz")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--out", type=Path, default=OUT)
    run(**vars(cli.parse_args()))
