"""Cross-check episode assignments and fixed H-JEPA panels. Read-only scoring utility.

Simulator arrays in this script are only used to look for accidental duplicate
sequences in the archives. They are never passed to a trained policy.
"""

import gc
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from fiber.data import DEFAULT_PREFIX, EVAL_SEEDS, FILE_NAMES, Episodes
from fiber.evaluate import save_result
from fiber.hbench import load_raw
from fiber.push_panels import prospective

HFILES = {
    "pusht": FILE_NAMES["pusht"],
    "cube": FILE_NAMES["cube"],
    "fourroom": "hjepa/fourroom_tp35_d1.h5",
    "ant": "hjepa/visual_antmaze_medium_explore_stitch_train.h5",
}


def assignment():
    out = {}
    for task, name in FILE_NAMES.items():
        with h5py.File("data/" + name) as h:
            lengths = h["ep_len"][:]
            assert lengths.sum() == len(h["action"])
        e = Episodes(lengths, DEFAULT_PREFIX[task], task)
        a = [e.public(100, i) for i in EVAL_SEEDS]
        ids = np.concatenate(a)
        lewm = e.public(50, 42)
        members = {
            "train": e.train,
            "val": e.val,
            "test": e.test,
            "audit": e.audit,
            "extra": e.extra,
        }
        public = np.unique(e.ep[np.r_[ids, lewm]])
        if task == "pusht":
            e = Episodes(lengths, int(lengths.sum()), task)
            members.update(
                train=e.train, study=e.study, reserve=e.reserve, prospective=e.ep[prospective(e)]
            )
        for i, (k, v) in enumerate(members.items()):
            assert len(np.unique(v)) == len(v)
            assert not len(np.intersect1d(v, public)), (task, k, "overlap with public")
            for key in list(members)[:i]:
                assert not len(np.intersect1d(v, members[key])), (task, k, key)
        item = dict(
            source_episodes=len(lengths),
            source_rows=int(lengths.sum()),
            primary_rows=len(np.unique(ids)),
            primary_episodes=len(np.unique(e.ep[ids])),
            lewm_episodes=len(np.unique(e.ep[lewm])),
            overlapping_draws=len(np.intersect1d(ids, lewm)),
            split_episodes={k: len(v) for k, v in members.items()},
        )
        if task == "tworoom" and Path("data/tworoom.grid.npz").is_file():
            with np.load("data/tworoom.grid.npz") as cache:
                tr = cache["episodes"]
            long = np.unique(
                e.ep[np.r_[tuple(e.public(n, i, 100) for n in (50, 100) for i in EVAL_SEEDS)]]
            )
            assert len(np.intersect1d(long, tr)) == 0
            item.update(long_train=len(tr), long_episodes=len(long))
        if task == "pusht":
            assert not np.any(e.train_mask[e.legacy_hold])
            item.update(
                prospective_episodes=len(prospective(e)), legacy_episodes=int(e.legacy_hold.sum())
            )
        out[task] = item
        print(task, item, flush=True)
    save_result("results/checks/split.json", out)


def hdata(task):
    file = Path("data") / HFILES[task]
    key = "state" if task in ("pusht", "fourroom") else "qpos"
    panel = load_raw(task)
    with h5py.File(file) as source:
        lengths = source["ep_len"][:]
        offset = source["ep_offset"][:]
        if task == "fourroom":
            trained = np.load("data/fourroom.grid.npz")["episodes"]
            assert np.array_equal(trained, np.arange(150, 950))
        elif task == "ant":
            trained = np.arange(len(lengths))
        else:
            prefix = DEFAULT_PREFIX["cube"] if task == "cube" else int(lengths.sum())
            trained = Episodes(lengths, prefix, task).train
        raw = source[key]
        a = raw[:, 0].astype(np.float64)
        ordered = np.argsort(a)
        sorted_a = a[ordered]
        eps = 1.0e-4 if key == "state" else 1.0e-6
        # Three anchors per task, including the start and goal. A match
        # requires agreement on every channel of five consecutive states.
        rows = []
        for i, sample in enumerate(panel["data"]):
            track = sample[key].cpu().numpy().astype(np.float64)
            found = []
            for s in (0, len(track) // 2, len(track) - 5):
                x = track[s, 0]
                lo, hi = np.searchsorted(sorted_a, [x - eps, x + eps])
                for j in ordered[lo:hi]:
                    ep = int(np.searchsorted(offset, j, side="right") - 1)
                    if j + 5 > offset[ep] + lengths[ep]:
                        continue
                    if np.max(np.abs(raw[j : j + 5].astype(np.float64) - track[s : s + 5])) <= eps:
                        found.append(
                            dict(anchor=s, match=int(j), episode=ep, trained=bool(ep in trained))
                        )
            rows.append(dict(index=i, matches=found))
        info = dict(
            task=task,
            source=str(file),
            key=key,
            tolerance=eps,
            anchors_per_task=3,
            consecutive_states=5,
            episodes_used=len(trained),
            unique_tasks=len(rows),
            unique_source_labels=len(set(map(int, panel["episodes_idx"]))),
            matching_tasks=sum(bool(r["matches"]) for r in rows),
            matching_trained=sum(any(m["trained"] for m in r["matches"]) for r in rows),
        )
        print(info, flush=True)
        save_result(f"results/checks/split_h_{task}.json", dict(**info, outcomes=rows))


if __name__ == "__main__":
    assignment()
    for name in HFILES:
        hdata(name)
        gc.collect()
