"""A held-out cross-sensor test on disjoint episodes of the original play log."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from fiberjepa import event_history as history
from fiberjepa import switches

from . import event_fit as fit
from . import event_frames as frames
from . import lights, lights_fit, reference
from . import protocol as p

START, END = 400, 528
LOCK = reference.DIR / "sensors.json"
FULL = fit.ROOT / "evaluation.npz"
DEV = fit.ROOT / "development.npz"


def specification():
    fit.report()
    return dict(
        training=p.digest(fit.LOCK),
        evaluation=p.digest(__file__),
        history=p.digest(history.__file__),
        rigs=list(fit.RIGS),
        methods=list(history.METHODS),
        start=START,
        end=END,
        primary=["cross_camera", "post", "carry", "single", "exact_set"],
        pairs=(END - START) // 2,
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == specification(), "Changed sensor protocol")
    return p.digest(LOCK)


def inputs():
    source = lights_fit.PLAY
    p.check(lights_fit.checksum(source) == lights_fit.PIN, "Different board recordings")
    count = END * lights_fit.LENGTH
    with ZipFile(source) as archive:
        x = frames.prefix(archive, "observations", count)
        end = frames.prefix(archive, "terminals", count).reshape(-1)
        np.testing.assert_array_equal(
            np.flatnonzero(end), np.arange(lights_fit.LENGTH - 1, count, lights_fit.LENGTH)
        )
        bits, depth = lights_fit.switches(x)
        change = (bits[1:] != bits[:-1]).any(1) & (end[:-1] == 0)
        ix = np.flatnonzero(change) + 1
        old = ix[
            ((ix // lights_fit.LENGTH) >= 320) & ((ix // lights_fit.LENGTH) < 392)
            | (ix // lights_fit.LENGTH < lights_fit.COUNT)
        ]
        used = {bytes(q) for q in np.packbits(bits[np.r_[old - 1, old]], axis=1)}
        ids = ix[ix >= START * lights_fit.LENGTH]
        pair = np.column_stack([ids - 1, ids])
        d = {k: frames.prefix(archive, k, count)[pair] for k in frames.COLS}
        np.testing.assert_array_equal(d["button_states"], bits[pair])
        seen = np.array(
            [bytes(q) in used for q in np.packbits(bits[pair].reshape(-1, fit.N), axis=1)]
        )
        d.update(
            arm=x[ids, 12:18].copy(),
            index=ids,
            event=depth[ids].argmin(1),
            repeat=seen.reshape(pair.shape),
        )
    p.check(len(np.unique(ids // lights_fit.LENGTH)) == END - START, "Missing test episode")
    return d


def capture(d, k, model, out):
    env = lights.make()
    lights.reset(env, 42, 1)
    lens = frames.Lens(env)
    try:
        for j, idx in enumerate(d["index"]):
            pix = []
            for h in (0, 1):
                env.unwrapped.set_state(*(d[col][j, h] for col in frames.COLS))
                img = lens.view(k)
                out.update(img.tobytes())
                pix.append(img)
            yield model.votes(np.stack(pix))
            if (j + 1) % 256 == 0:
                print("Rig", k, j + 1, len(d["index"]), int(idx), flush=True)
    finally:
        lens.close()
        env.close()


def build(dev):
    truth, _ = lights_fit.verify()
    inverse = switches.binary_inverse(truth["bit_change"])
    result = {}
    if not dev:
        pool = inputs()
    for k, name in enumerate(fit.RIGS):
        model, _ = fit.load(name)
        h = sha256()
        if dev:
            photos, d = frames.load("dev_" + name)
            h.update(photos.tobytes())
            votes = model.votes(photos)
            d["repeat"] = np.zeros((len(photos), 2), bool)
        else:
            select = (pool["index"] // lights_fit.LENGTH - START) % 2 == k
            d = {key: arr[select] for key, arr in pool.items()}
            votes = np.stack(list(capture(d, k, model, h)))
        xy = fit.poses(d["arm"])[:, :2]
        pred = history.recognize(model, xy)
        # The learned event stream is now complete. Scoring labels and contact
        # identities below only enter diagnostics and the evaluator.
        coords = switches.parity(d["button_states"], inverse)
        record = dict(
            pictures=np.frombuffer(h.digest(), np.uint8),
            positions=xy,
            press=pred,
            votes=votes.astype(np.int16),
            truth=coords,
            command=d["event"],
            repeat=d["repeat"],
            index=d["index"],
        )
        result.update({name + "_" + key: val for key, val in record.items()})
    return result


def run(dev=False):
    verify()
    dest = DEV if dev else FULL
    data = build(dev)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as d:
            p.check(set(d) == set(data), "Different fields")
            for k, x in data.items():
                np.testing.assert_array_equal(x, d[k], err_msg=k)
    else:
        with dest.open("xb") as f:
            np.savez_compressed(f, **data)
    print("Verified", dest, p.digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("lock", "development", "test"))
    a = parser.parse_args()
    if a.op == "lock":
        p.check(not DEV.exists() and not FULL.exists(), "Already evaluated")
        with LOCK.open("x") as f:
            json.dump(specification(), f, indent=2)
            f.write("\n")
        print(verify())
    else:
        run(a.op == "development")
