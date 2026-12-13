"""Controls with the same architecture, optimizer and final score as embed.

Only the nominal three quantities used to compare options are predicted.
A fixed linear map repeats them to fill the same forty outputs. Instant uses
only proximity after five moves. Point adds mean and best proximity after
replanning. Neither model receives training targets for nearby goals.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from experiments.transfer.records import read, require, sha, write
from fiber.branch.model import DEPTH, Choice

from .audit import checkpoint
from .dataset import load
from .fit import BATCH, FILES, OUT, STEPS, cpu, evaluate, fit
from .opportunity import Project
from .policy import Policy
from .practice import GROUPS, LEARN, ROOT
from .run import run

CONTROL = ("instant", "point")
ROWS = (1, 106, 211)
SCRIPT = Path("experiments/branch/targets.py")


@torch.no_grad()
def set_targets(data, mode):
    """A direct standardized loss replicated over the code channels.

    Set a complete orthonormal *row* for each nominal scalar. Multiplication
    by the transposed matrix averages the original predictions back to the
    three quantities. The other 312 coordinates always reconstruct to zero.
    """
    require(mode in CONTROL, "Control")
    field = data["field"]
    project = Project().to(field.device)
    project.basis.zero_()
    project.center.zero_()
    project.scale.fill_(1.0)
    widths = ROWS if mode == "point" else ROWS[:1]
    for i, row in enumerate(widths):
        subset = slice(i, DEPTH, len(widths))
        n = len(range(i, DEPTH, len(widths)))
        values = field[..., row][data["valid"]].double()
        require(len(values) > 1 and torch.isfinite(values).all(), "Field values")
        sd = values.std(unbiased=False).clamp_min(0.08)
        project.center[row] = values.mean()
        project.basis[row, subset] = 1.0 / math.sqrt(n)
        project.scale[subset] = sd / math.sqrt(n)
    project.retained.fill_(1.0)
    return project


@torch.no_grad()
def check(project, data, mode):
    y = data["field"]
    z = project(y)
    q = project.reconstruct(z)
    columns = ROWS if mode == "point" else ROWS[:1]
    require(
        torch.allclose(q[..., list(columns)], y[..., list(columns)], atol=5.0e-6, rtol=1.0e-5),
        "Target readout",
    )
    return {**data, "latent": z}


def train(seed, device, root=ROOT, out=OUT):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data, dev, _ = load(root, device, LEARN, GROUPS - LEARN)
    original = read(out / f"embed_{seed}.json")
    require(
        sha(root / "index.json") == original["training"]
        and original["steps"] == STEPS
        and original["files"] == {str(p): sha(p) for p in FILES},
        "Training",
    )
    for mode in CONTROL:
        target = set_targets(data, mode)
        train_set = check(target, data, mode)
        valid_set = check(target, dev, mode)
        path = out / f"{mode}_{seed}.pt"
        require(not path.exists() and not path.with_suffix(".json").exists(), "Training in place")
        net, history, digest = fit(train_set, "embed", seed, STEPS, BATCH, device)
        require(digest == original["receipt"], "Sampler")
        with torch.no_grad():
            _, errors = evaluate(net, valid_set, target, "embed")
        record = dict(
            files=original["files"],
            training=original["training"],
            setup=original["setup"],
            seed=seed,
            steps=STEPS,
            batch=BATCH,
            learn=LEARN,
            parameters=sum(x.numel() for x in Choice().parameters()),
            mode=mode,
            receipt=digest,
            history=history,
            errors=errors,
            target_source=sha(SCRIPT),
        )
        with path.with_suffix(".part").open("xb") as f:
            torch.save(
                dict(**record, model=cpu(net.state_dict()), projection=cpu(target.state_dict())), f
            )
        path.with_suffix(".part").replace(path)
        write(path.with_suffix(".json"), dict(**record, sha256=sha(path)))
        checkpoint(mode, seed, out)
        print(mode, seed, errors, flush=True)


class Narrow(Policy):
    def __init__(self, tag, fit, device):
        require(tag in CONTROL, "Control")
        super().__init__("embed", fit, device)
        net, p, c = checkpoint(tag, fit)
        require(sha(SCRIPT) == c["target_source"], "Different target source")
        # Replace the entire network and every projection buffer before use.
        self.search.net = net.eval().to(device)
        self.search.projection = p.eval().to(device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "pilot", "smoke"))
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--device", default="cuda")
    opt = cli.parse_args()
    if opt.stage == "fit":
        train(opt.seed, opt.device)
    else:
        for attr in CONTROL:
            run(opt.stage, attr, opt.seed, device=opt.device, factory=Narrow)
