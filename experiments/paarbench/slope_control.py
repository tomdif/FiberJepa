"""Run the equal-duration continuation on the three Shift test cohorts.

Invoke from the unmodified upstream checkout with Fiber Slope installed.
"""

from __future__ import annotations

import json
from pathlib import Path

PARENT = "fiber_slope"
CONTROL = "slope_continued"
TASK = "pushobj_shift"
PARAMS = dict(pred_lr=0.002, mix=0.8, steps=5, horizon=5, memory=6, training_rule="slope")


def run():
    from paarbench.runner import run_column
    from paarbench.settings import SETTINGS

    output = Path("results") / CONTROL / f"{TASK}.json"
    if output.exists():
        raise FileExistsError(output)
    params = dict(PARAMS, training_rule="continued")
    raw = {}
    panel = SETTINGS[TASK]
    for seed in panel.test_seeds:
        cohort = f"test{seed}"
        result = run_column(
            panel,
            cohort,
            CONTROL,
            method_name=PARENT,
            params=params,
            gpus=["0"],
            episode_isolation=False,
        )
        if result.success is None or result.n != panel.cohort_n:
            raise ValueError("Incomplete control")
        raw[cohort] = result.to_dict()
        print("Complete", cohort, result.n, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        method=PARENT,
        tag=CONTROL,
        setting=TASK,
        submission=False,
        params=params,
        cohorts=raw,
        pooled_success=sum(r["success"] for r in raw.values()) / len(raw),
    )
    with output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    run()
