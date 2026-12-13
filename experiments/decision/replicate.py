"""Independent refit with a separate output root and explicit divergence checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, write

from .analysis import compute, selected
from .source import BASE, HOME, archive, dataset, digest, fitting, load
from .study import BASIS, DOC, TAGS, build, select, setup, verify


def repeat(root, folder):
    from collections import Counter

    setup()
    published = verify(folder)
    folder.mkdir(parents=True, exist_ok=False)
    weights = build(root, folder)
    report = {"matches_fits": weights == published["weights"], "weights": weights}
    write(folder / "fits.json", report)
    fresh = {"weights": weights}
    with dataset(root) as data:
        x = load(data, "independent_256")
        actions, checks = select(root, folder, fresh, x)
        acts = {str(s): digest(actions[str(s)]) for s in BASIS}
        original = read(DOC / "predictions.json")["selected"]
        prediction = dict(
            order=checks, selected=acts, agrees={s: h == original[s] for s, h in acts.items()}
        )
        write(folder / "choices.json", prediction)
        np.savez_compressed(folder / "selections.npz", **actions)
        for group in ("confirmation", "calibration"):
            if group == "calibration":
                all_x, labels, cal = fitting(data)
                x = {k: v[cal] for k, v in all_x.items()}
                actions, _ = select(root, folder, fresh, x)
                y = labels[cal]
            else:
                y = archive(data, f"{BASE}/independent_256/labels.npz", ["success"])["success"]
            prior = read(DOC / f"{group}-counts.json")
            require(
                prior["n"] == len(y)
                and prior["best"] == int(y.any(1).sum())
                and prior["total_good"] == int(y.sum()),
                "Population changed",
            )
            patterns = {}
            for s in BASIS:
                chosen = actions[str(s)]
                ok = selected(x["candidate_ids"], chosen, y)
                require(ok.shape == (len(y), len(TAGS)), "Selection dimension")
                patterns[str(s)] = dict(
                    sorted(Counter("".join(map(str, r)) for r in ok.astype(int)).items())
                )
            out = compute({**prior, "patterns": patterns}, group == "confirmation")
            write(
                folder / f"{group}.json",
                dict(matches_results=out == read(DOC / f"{group}.json"), result=out),
            )
            print(group, out["by_fit"][str(BASIS[0])])
    print(
        "Identical fits",
        report["matches_fits"],
        "identical confirmation choices",
        prediction["agrees"],
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--root", type=Path, default=HOME)
    c.add_argument("--folder", required=True, type=Path)
    repeat(**vars(c.parse_args()))
