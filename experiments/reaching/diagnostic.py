"""Post hoc input interventions on already scored banks. No parameters are updated."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import torch

from experiments.decision import source
from experiments.decision.fit import material
from experiments.decision.signals import inputs
from experiments.transfer.records import read, require, write

from .choose import CHOICES, DOC, LEARNED, push, verify
from .inputs import BASE, FIELDS, load, load_code, measure

SUMMARY = DOC / "diagnostic.json"
FEATURES = DOC / "features.csv"


def groups():
    g = {"terminal": list(range(111))}
    t = 111
    for w in ("lewm", "temporal"):
        for name, n in zip(
            ("distance", "rank", "change", "speed", "straight"), (5, 5, 4, 4, 1), strict=True
        ):
            g[w + "_" + name] = list(range(t, t + n))
            t += n
    g["path_similarity"] = list(range(t, t + 90))
    return g


def interventions(g):
    def part(test):
        return [i for k, v in g.items() if test(k) for i in v]

    return {
        "original": [],
        **g,
        "all_path": part(lambda k: k != "terminal"),
        "one_path_lewm": part(lambda k: k.startswith("lewm_")),
        "one_path_temporal": part(lambda k: k.startswith("temporal_")),
        "both_paths": part(lambda k: "_" in k and k != "path_similarity"),
        "physical_scale": part(lambda k: k.endswith(("_distance", "_speed", "_change"))),
        "rank": part(lambda k: k.endswith("_rank")),
        "speed": part(lambda k: k.endswith("_speed")),
        "straight": part(lambda k: k.endswith("_straight")),
    }


def replace(x, indices, mode, net):
    y = x.clone()
    if indices:
        if mode == "constant":
            y[..., indices] = x[..., indices].mean(1, keepdim=True)
        elif mode == "center":
            y[..., indices] = net.mean[indices]
        else:
            raise ValueError(mode)
    return y


def inspect_features(data, nets):
    file = io.StringIO()
    w = csv.writer(file, lineterminator="\n")
    w.writerow(
        ["task", "group", "coordinates", "median_within_bank_sd", "mean_absolute_z", "pct_clipped"]
    )
    for label, (feat, *_) in data.items():
        net = nets["trajectory_region"][push.BASIS[0]]
        for k, inds in groups().items():
            z = ((feat[..., inds] - net.mean[inds]) / net.sd[inds]).abs()
            across = feat[..., inds].std(1).median()
            stats = [across, z.mean(), 100.0 * (z > 5).float().mean()]
            w.writerow([label, k, len(inds), *[format(float(s), ".6f") for s in stats]])
    return file.getvalue()


def candidate(logits, ids):
    """PushT IDs can reach 255. Reacher IDs stop at 63."""
    best = logits == logits.amax(1, keepdim=True)
    require(
        torch.isfinite(logits).all() and (ids < torch.iinfo(ids.dtype).max).all(), "Input scores"
    )
    return ids.masked_fill(~best, torch.iinfo(ids.dtype).max).amin(1)


def trial(feat, y, ids, models, ref):
    g = groups()
    require(feat.shape == (len(y), 63, 239), "Input order")
    first = {}
    r = {}
    for mode in ("constant", "center"):
        q = {}
        for k, inds in interventions(g).items():
            tags = {}
            for tag, nets in models.items():
                info = []
                for s, net in nets.items():
                    z = replace(feat, inds, mode, net)
                    proposed = candidate(net(z)[0], ids)
                    hit = ((proposed[:, None] == ids) & y).any(-1)
                    if k == "original":
                        require(int(hit.sum()) == ref[str(s)][tag], "Original score")
                        first[tag, s] = hit
                    base = first[tag, s]
                    info.append(
                        [int(hit.sum()), int((hit & ~base).sum()), int((base & ~hit).sum())]
                    )
                tags[tag] = info
            q[k] = tags
        r[mode] = q
    return r


@torch.no_grad()
def execute(root, folder):
    verify()
    push.setup()
    register = push.verify(folder, True)
    nets = {
        tag: {
            s: push.restore(
                folder / f"fit_{s}" / (tag + ".pt"), register["weights"][str(s)][tag], s, tag
            )
            for s in push.BASIS
        }
        for tag in LEARNED
        if tag.startswith("trajectory")
    }
    models = load_code(root)
    rows = {}
    with source.dataset(root) as a:
        data = source.load(a, "independent_256")
        x = material(data)
        labels = source.archive(a, source.BASE + "/independent_256/labels.npz", ["success"])[
            "success"
        ]
        reference = read(push.DOC / "confirmation.json")["by_fit"]
        sets = {
            "pusht": (
                inputs(x, "trajectory"),
                torch.as_tensor(labels),
                torch.from_numpy(data["candidate_ids"]),
                reference,
            )
        }
        for split in ("calibration", "train"):
            d = load(a, split)
            bank = {k: torch.as_tensor(d[k]).float() for k in FIELDS}
            bank["candidate_ids"] = torch.from_numpy(d["candidate_ids"])
            z = torch.cat(
                [
                    measure(models, {k: v[i : i + 16] for k, v in bank.items()})[0]
                    for i in range(0, len(d["candidate_ids"]), 16)
                ]
            )
            require(
                source.digest(z.numpy()) == read(CHOICES)["splits"][split]["features"], "Inputs"
            )
            bank["features"] = z
            labels = source.archive(a, f"{BASE}/{split}/labels.npz", ["success"])["success"]
            reference = {s: v["hits"] for s, v in read(DOC / "scores.json")[split]["fits"].items()}
            sets[split] = (
                inputs(bank, "trajectory"),
                torch.from_numpy(labels),
                bank["candidate_ids"],
                reference,
            )
    summary = inspect_features(sets, nets)
    for k, (f, y, ids, ref) in sets.items():
        rows[k] = trial(f, y, ids, nets, ref)
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=source.HOME)
    p.add_argument("--push", type=Path, default=push.RUN)
    p.add_argument("--write", action="store_true")
    opts = p.parse_args()
    text, result = execute(opts.root, opts.push)
    if opts.write:
        write(SUMMARY, result)
        with FEATURES.open("x") as f:
            f.write(text)
    require(read(SUMMARY) == result and FEATURES.read_text() == text, "Diagnostic changed")
    for k, r in result.items():
        print(k, {b: v["trajectory_region"][0][0] for b, v in r["constant"].items()})
