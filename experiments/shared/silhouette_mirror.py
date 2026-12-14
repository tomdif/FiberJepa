"""Validate mirrored action and image replay without running a learned policy."""

import numpy as np

from . import silhouette_cases as cases
from . import silhouette_panels as env
from .transcript import check, sha
from .transfer import setup


def witness(row, i):
    hit = row["reached"]
    physical = np.asarray(row["path"][:hit], dtype="<f8")
    requested = cases.reflection(physical).astype("<f4")
    return dict(
        row=i * 2,
        episode=i,
        start=0,
        success=True,
        first_hit=hit,
        actions=requested.tolist(),
        actions_sha256=sha(np.pad(requested, ((0, 90 - hit), (0, 0))).tobytes()),
        applied_sha256=sha(physical.tobytes()),
    )


def main():
    setup()
    rows = env.draw(env.MIRROR)
    tape = [witness(r, i) for i, r in enumerate(rows)]
    check(len(rows) == 512, "Task count")
    with env.scene(env.MIRROR) as db:
        env.replay(db, tape, env.MIRROR)
    print("Verified mirrored first hits for", len(rows), "reference paths")


if __name__ == "__main__":
    main()
