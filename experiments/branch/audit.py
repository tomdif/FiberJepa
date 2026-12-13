"""Audit the physical reach of the fixed training and validation trees."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import read, require, sha, write
from fiber.branch.model import Choice

from .dataset import load
from .fit import BATCH, FILES, MODES, OUT, STEPS, predict
from .opportunity import Project
from .practice import GROUPS, LEARN, ROOT
from .selection import alternatives

DOC = Path("benchmarks/paarbench/branch")


def description(d):
    ok = d["valid"]
    more = d["more"] & ok[..., None]
    early = d["grade"][..., 0].bool()
    later = early | d["grade"][..., 1].bool()
    possible = early | d["grade"][..., 2].bool()
    row = dict(
        n=len(ok),
        episodes=len(d["source"][:, 0].unique()),
        effective_prefixes=int(ok.sum()),
        effective_leaves=int(more.sum()),
    )
    for name, x in (("five", early), ("ten", later), ("ten_all", possible)):
        several = (x & ok).any(-1) & (~x & ok).any(-1)
        row[name] = dict(
            mixed=int(several.sum()),
            bank=int(x[:, 0].sum()),
            random=round(float(((x & ok).sum(-1).double() / ok.sum(-1)).sum()), 5),
            best=int((x & ok).any(-1).sum()),
            all=int((x | ~ok).all(-1).sum()),
        )
    return row


def records(root=ROOT):
    fit, valid, p = load(root)
    d = dict(
        sampling=read(root / "setup.json"),
        train=description(fit),
        validation=description(valid),
        retained=float(p.retained),
        release=sha(root / "index.json"),
    )
    return d


def summary(m):
    return dict(
        early=int(m["early"].sum()),
        regular=int(m["regular"].sum()),
        available=int(m["available"].sum()),
        change=int((m["choice"] != 0).sum()),
        regret=round(float(m["regret"].double().mean()), 7),
    )


def checkpoint(mode, seed, folder=OUT):
    path = folder / f"{mode}_{seed}.pt"
    c = torch.load(path, map_location="cpu", weights_only=True)
    record = read(path.with_suffix(".json"))
    require(
        record
        == dict(
            **{k: v for k, v in c.items() if k not in ("model", "projection")}, sha256=sha(path)
        ),
        "Record",
    )
    require(
        c["steps"] == STEPS == c["history"][-1]["through"]
        and c["batch"] == BATCH
        and c["learn"] == LEARN,
        "Training",
    )
    require(
        c["files"] == {str(f): sha(f) for f in FILES} and c["mode"] == mode and c["seed"] == seed,
        "Source files",
    )
    net = Choice()
    net.load_state_dict(c["model"])
    p = Project()
    p.load_state_dict(c["projection"])
    return net.eval(), p, c


@torch.no_grad()
def score(seed, modes, root=ROOT, folder=OUT, save=None):
    # Validation rows remain paired across all methods. This is practice data.
    _, d, _ = load(root, learn=1)
    report = {}
    arrays = {"source": d["source"].numpy()}
    reference = None
    for mode in modes:
        m, p, c = checkpoint(mode, seed, folder)
        require(c["training"] == sha(root / "index.json"), "Data")
        require(reference is None or reference == c["receipt"], "Batch schedule")
        reference = c["receipt"]
        out = predict(m, d["feats"], p, mode)
        args = [d[k] for k in ("grade", "soft", "valid", "score", "terminal", "goal", "offset")]
        for tag in ["bank", mode] if not report else [mode]:
            for label, a in alternatives(*args, out, tag).items():
                report[label] = summary(a)
                print(label, *report[label].values(), flush=True)
                for k, v in a.items():
                    arrays[f"{label}__{k}"] = v.numpy()
    if save:
        save.mkdir(parents=True, exist_ok=True)
        write(save / f"validation_{seed}.json", report)
        np.savez_compressed(save / f"validation_{seed}.npz", **arrays)
    return report


def check_file(path):
    d = read(path)
    require(d["sampling"]["groups"] == GROUPS and d["sampling"]["learn"] == LEARN, "Split")
    for name, count, episodes in (("train", 25920, 6480), ("validation", 2880, 720)):
        v = d[name]
        require(v["n"] == count and v["episodes"] == episodes, "Population")
        for k in ("five", "ten", "ten_all"):
            q = v[k]
            require(
                q["all"] <= q["bank"] <= q["best"] <= count and q["best"] - q["all"] == q["mixed"],
                "Choice accounting",
            )
            require(q["all"] <= q["random"] <= q["best"], "Uniform selector")
    print("Verified", d["train"]["n"] + d["validation"]["n"], "decision trees")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path)
    cli.add_argument("--models", type=Path, default=OUT)
    cli.add_argument("--save", type=Path)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--test", nargs="+", choices=list(MODES))
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.test:
        score(a.seed, a.test, a.root or ROOT, a.models, a.save)
    else:
        f = (a.save or DOC) / "practice.json"
        if a.root:
            info = records(a.root)
            if a.save:
                a.save.mkdir(parents=True, exist_ok=True)
                write(f, info)
            require(read(f) == info, "Practice changed")
        check_file(f)
