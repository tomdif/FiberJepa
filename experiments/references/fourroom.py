"""An additional HWM L3 reference on the same published FourRoom tasks."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import compact, save_or_compare
from .simulator import FOLDER, evaluate

DEST = FOLDER / "hwm"


def check(root=None, out=None):
    if out is not None and (out.exists() or root is None):
        raise ValueError("Export requires a new directory and full traces")
    runs = {} if root is not None else compact(DEST)
    tables = evaluate(
        runs, root, tasks=("fourroom",), families=("hwm_l3",), archive_key="solver-fourroom"
    )
    save_or_compare(DEST, out, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    check(**vars(cli.parse_args()))
