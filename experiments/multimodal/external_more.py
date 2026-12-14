"""Additional frozen-model checks under the fixed MotionSense protocol."""

from __future__ import annotations

import argparse

import numpy as np

from . import external_motion, external_report, freeze, tables
from .download import digest
from .robot_data import ensure

GROUPS = {
    "integration": tables.NAMES["integration"][:3],
    "temporal": freeze.TEMPORAL,
    "paths": freeze.PATHS,
    "sphere": freeze.SPHERE,
    "continual": ("shared12_s0", "shared12_s42", "shared12_s3072"),
}


def comparison(name, reference, protocol):
    _, base = external_report.record(reference, protocol, None)
    result, data = external_report.record(name, protocol, base)
    result.update(
        parent=reference,
        parent_sha=tables.identity(reference),
        paired=external_report.pairs(data, base),
    )
    return result


def run(group, write=False):
    spec = external_motion.check()
    reports = {
        name: comparison(name, base, spec)
        for name, base in zip(GROUPS[group], tables.REPEATS, strict=True)
    }
    ensure(len(reports) == 3, "Missing repeat")
    means = {
        k: np.mean([v["metrics"][k] for v in reports.values()], axis=0).tolist()
        for k in ("model_5", "model_18", "model_error")
    }
    report = dict(protocol=digest(external_motion.LOCK), models=reports, means=means)
    tables.setfile(tables.FOLDER / ("external_" + group + ".json"), report, write)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = run(a.group, a.write)
    for name, v in result["models"].items():
        print(
            name,
            *[round(v["metrics"][k] * 100, 3) for k in ("model_5", "model_18")],
            {
                k: [round(n, 3) for n in (x["difference"], *x["ci95"])]
                for k, x in v["paired"].items()
                if k.startswith("accuracy")
            },
        )
    print(result["means"])
