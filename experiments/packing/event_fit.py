"""Learn an optical action space independently from each bank of cameras."""

from __future__ import annotations

import argparse
from dataclasses import fields

import numpy as np

from fiberjepa import switch_vision as v
from fiberjepa import switches

from . import analysis, lights_fit, reference
from . import event_frames as frames
from . import protocol as p

ROOT = p.ROOT / "sensors"
RIGS = ("a", "b")
LOCK = reference.DIR / "sensors_fit.json"
N = 24


def poses(arm):
    x = arm.astype(float)
    return np.column_stack((x[:, :3] * 0.1 + [0.425, 0, 0], np.arctan2(x[:, 4], x[:, 3])))


def adjacent(index):
    p.check(np.all(np.diff(index) > 0), "Wrong order")
    return np.diff(index // lights_fit.LENGTH) == 0


def summary(model, facts, truth):
    order = v.correspondence(truth["pose"], model.pose[:, :3])

    def sort(matrix):
        return np.sort(2 ** np.arange(N) @ matrix)

    s = sort(truth["bit_change"])
    matched = np.array_equal(s, sort(model.flips[order]))
    dist = np.linalg.norm(truth["pose"][:, :2] - model.pose[order, :2], axis=1)
    return dict(
        action_order=order.tolist(),
        matched=matched,
        raw_matched=np.array_equal(s, sort(facts["raw"][order])),
        different_entries=int(np.sum(model.flips != facts["raw"])),
        events=len(facts["assignments"]),
        minimum_seen=int(facts["seen"].min()),
        pixels=int(len(model.index)),
        worst_center_mm=round(float(dist.max()) * 1000, 5),
    )


def fitted(name):
    return ROOT / (name + ".npz")


def train(name):
    x, d = frames.load(name)
    wrist = poses(d["arm"])
    same = adjacent(d["index"])
    model, info = v.fit(x, wrist, same, N)
    # The ground truth fields below are accessed for diagnostic checks only.
    a = lights_fit.verify()[0]
    summary_check = summary(model, info, a)
    mapping = np.asarray(summary_check["action_order"])
    expected = mapping[d["event"]]
    logs = dict(
        **info,
        votes=model.votes(x).astype(np.int16),
        expected=expected,
        consecutive=same,
        arm=wrist,
    )
    path = fitted(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(**vars(model), **logs, digest=np.frombuffer(bytes.fromhex(p.key(x)), np.uint8))
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            p.check(set(old) == set(data), "Changed fields")
            for k, z in data.items():
                np.testing.assert_array_equal(old[k], z, err_msg=k)
    else:
        np.savez_compressed(path, **data)


def load(name):
    with np.load(fitted(name), allow_pickle=False) as f:
        d = dict(f)
    m = v.Sensor(**{k.name: d.pop(k.name) for k in fields(v.Sensor)})
    return m, d


def verify(name, truth):
    model, d = load(name)
    np.testing.assert_array_equal(model.inverse, switches.binary_inverse(model.flips))
    ids = v.location_groups(d["arm"][:, :2], N)
    np.testing.assert_array_equal(ids, d["assignments"])
    wrist = np.stack([np.median(d["arm"][ids == j], axis=0) for j in range(N)])
    np.testing.assert_array_equal(wrist, model.pose)
    p.check(
        model.shape.tolist() == [2, frames.SIDE, frames.SIDE, 3]
        and len(set(model.index)) == len(model.index)
        and model.index.min() >= 0
        and model.index.max() < 2 * frames.SIDE**2
        and model.readout.shape == (len(model.index), N)
        and np.isin(model.readout, [0, 1]).all()
        and (model.readout.sum(1) == 1).all(),
        "Sensor",
    )
    vv = d["votes"].astype(float)
    x = v.adjacent(vv, d["consecutive"])
    for q, values in (
        (vv, (d["raw"], d["raw_seen"], d["raw_changes"])),
        (x, (model.flips, d["seen"], d["changes"])),
    ):
        for actual, expected in zip(v.learn_effects(q, ids, N), values, strict=True):
            np.testing.assert_array_equal(actual, expected)
    return dict(
        **summary(model, d, truth),
        locations_correct=int((ids == d["expected"]).sum()),
        data=p.digest(fitted(name)),
        frames=d["digest"].tobytes().hex(),
    )


def report(write=False):
    truth, meta = lights_fit.verify()
    fits = {name: verify(name, truth) for name in RIGS}
    a, b = (load(n)[0] for n in RIGS)
    order = v.correspondence(a.pose, b.pose)
    dist = np.linalg.norm(a.pose[:, :2] - b.pose[order, :2], axis=1)
    doc = dict(
        source=p.digest(__file__),
        frames=p.digest(frames.__file__),
        model=p.digest(v.__file__),
        switches=p.digest(switches.__file__),
        state=meta["model"],
        ranges={k: list(q) for k, q in frames.GROUPS.items()},
        play=lights_fit.PIN,
        fits=fits,
        a_to_b=order.tolist(),
        max_pair_mm=round(float(dist.max() * 1000), 5),
    )
    analysis.save(LOCK, doc, write)
    return doc


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--fit", action="store_true")
    q.add_argument("--write", action="store_true")
    args = q.parse_args()
    if args.fit:
        for name in RIGS:
            train(name)
    print(report(args.write))
