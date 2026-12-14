"""Reproduce all pilot scores and the first microphone sensitivity analysis."""

import argparse
import json

import numpy as np

from . import audit, streams, synchrony
from .robot_data import ensure

MODELS = (
    "prototype",
    "prototype_small",
    "reference_micro",
    "reference_small",
    "motion_small",
    "spatial_small",
)


def episode_means(data, keys):
    episodes = np.unique(data["cluster"])
    return episodes, np.array(
        [
            [np.mean(data[k][data["cluster"] == ep], dtype=np.float64) for k in keys]
            for ep in episodes
        ]
    )


def paired_audio(data, replicates=20000):
    episodes, values = episode_means(data, synchrony.MODES)
    task = episodes // 1000
    idx = np.hstack(
        [
            np.random.default_rng(4428 + int(t)).choice(
                np.flatnonzero(task == t), (replicates, int((task == t).sum()))
            )
            for t in np.unique(task)
        ]
    )
    result = {}
    for i, mode in enumerate(synchrony.MODES):
        delta = values[:, i] - values[:, 0]
        result[mode] = dict(
            cm=float(values[:, i].mean()),
            by_task=[float(values[task == t, i].mean()) for t in np.unique(task)],
            lower_with_full=int((delta > 0).sum()),
            higher_with_full=int((delta < 0).sum()),
            difference=float(delta.mean()),
            ci95=np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist(),
        )
    return result


def pilot(name):
    details = audit.trace(name)
    key = details["sha256"]
    panels = {}
    initial = name.startswith("prototype")
    for domain in details["loss"]:
        if domain == "explore":
            continue
        meta, _ = audit.panel(
            name, domain, "dev", key, section="development" if initial else "eval"
        )
        panels[domain] = meta
    item = dict(fit=details, measurements=panels)
    if not initial:
        meta, _ = audit.intervention("voice", name, "dev", key)
        item["voice"] = meta
    if "soundact" in panels:
        item["early"] = audit.intervention("listening", name, "dev", key)[0]
        audio = audit.intervention("synchrony", name, "dev", key)[1]
        item["microphones"] = paired_audio(audio)
        item["embeddings"] = {
            domain: audit.panel(name, domain, "dev", key, section="recall")[0] for domain in panels
        }
    return item


def percentage(x):
    return f"{100 * x:.2f}%"


def summary(raw):
    results = {}
    for name, item in raw.items():
        v = item["measurements"]
        r = item["fit"]
        rows = {k: m["metrics"] for k, m in v.items()}
        results[name] = dict(
            parameters=r["parameters"],
            updates=r["steps"],
            speech=percentage(rows["speech"]["rank_top1"]),
            task=percentage(rows["libero"]["rank_top1"]),
            droid=round(rows["droid"]["all_cm"], 3),
            cart=round(rows["shear"]["all_cart"], 3),
            ordered=percentage(rows["shear"]["all_cart_order"]),
            clipped=percentage(r["clipped"] / r["steps"]),
        )
    return results


def run(write=False):
    audit.start()
    audit.verify_release("multimodal-development")
    raw = {name: pilot(name) for name in MODELS}
    specialists = {d: audit.specialist(d, "dev")[0] for d in streams.ROBOT}
    result = dict(summary=summary(raw), models=raw, linear=specialists)
    file = audit.PAPER / "development.json"
    for k, v in result["summary"].items():
        print(k, *v.values())
    if write:
        file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    else:
        ensure(audit.record(file) == result, "Different development results")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
