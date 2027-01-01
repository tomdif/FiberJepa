"""Archive the five steps strictly before each start, on development only."""

import json
from pathlib import Path

import numpy as np

from fiber import data

from .omni_v12_cache import file_digest, save_json
from .omni_v12_novel import REGISTRY

BASE = Path("results/multimodal/omni_v12")
OUT = BASE / "comparison/prior_window"
FIRST = 32
SIZE = 16
WIDTH = 5


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    for task, digest in REGISTRY.items():
        ref = BASE / "fresh" / (task + ".json")
        assert file_digest(ref) == digest
        spec = json.loads(ref.read_text())
        assert file_digest(Path(data.__file__)) == spec["archive"]
        records = []
        with data.Archive(task, root="/root/jepa-lab/data") as db:
            for i in range(FIRST, FIRST + SIZE):
                row, start, ep = [spec[k][i] for k in ("row", "start", "episode")]
                assert row - start == spec["offset"][i] == db.episodes.offsets[ep]
                assert db.episodes.st[row] == start and db.episodes.ep[row] == ep
                n = min(start, WIDTH)
                idx = np.arange(row - n, row)
                assert (db.episodes.ep[idx] == ep).all()
                actions = np.zeros((WIDTH, db.act.shape[1]), np.float32)
                if n:
                    actions[-n:] = db._f["action"][row - n : row]
                assert np.isfinite(actions).all()
                assert np.array_equal(actions, db.histories([row], WIDTH)[0])
                records.append(
                    dict(
                        i=i,
                        row=row,
                        start=start,
                        episode=ep,
                        pad=WIDTH - n,
                        rows=idx.tolist(),
                        history=actions.tolist(),
                    )
                )
        item = dict(
            task=task,
            code=file_digest(Path(__file__)),
            archive=spec["archive"],
            registry=digest,
            width=WIDTH,
            records=records,
            criterion="Development only. Rows strictly before t, in the same episode with raw zero left padding. Feed the most recent four to the native four-command model. Never read the command at t. Same input for both goals.",
        )
        dst = OUT / (task + ".json")
        if dst.exists():
            assert item == json.loads(dst.read_text())
        else:
            save_json(dst, item)
        print(task, len(records), sum(r["pad"] for r in records), file_digest(dst), flush=True)


if __name__ == "__main__":
    run()
