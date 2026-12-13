"""Recompute reference tables. With --traces, also verify numerical archives."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.droid.analyze import check

from . import droid, simulator
from .analysis import compact, save_or_compare


def check_all(suite, traces=None, out=None):
    if out is not None:
        check(traces is not None and not out.exists(), "Use a fresh folder with --traces")
    module = {"simulator": simulator, "droid": droid}[suite]
    folder = module.FOLDER
    data = {} if traces is not None else compact(folder)
    files = module.evaluate(data, traces)
    save_or_compare(folder, out, files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["simulator", "droid"])
    p.add_argument("--traces", type=Path)
    p.add_argument("--out", type=Path)
    check_all(**vars(p.parse_args()))
