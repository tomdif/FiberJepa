"""Simulated PiPER diagnostic. Restrict commanded slew to the published rate.
Separate missed grasps from release errors by recording the realized path
in the evaluator only, after committing the whole command sequence.
"""

import numpy as np

from .omni_v12_piper_parallax import Parallax
from .omni_v12_piper_phase import anchors

ARMS = ["front", "both", "clockwise", "counter", "stay", "earlier", "retain"]
JOINTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def govern(seq, limit=0.28 / 50):
    # Arm targets in radians, zero initial command from public task contract.
    q = seq[:, JOINTS]
    out = np.zeros_like(q)
    prev = out[-1].copy()
    for t, row in enumerate(q):
        prev = prev + np.clip(row - prev, -limit, limit)
        out[t] = prev
    result = seq.copy()
    result[:, JOINTS] = out
    assert abs(np.diff(np.vstack([np.zeros((1, 12)), out]), axis=0)).max() <= limit + 1.0e-10
    assert abs(result[-1] - seq[-1]).max() < 1.0e-3
    return result


def refine(seq, orig, arm):
    _, close, shut, opening, opened, _ = anchors(seq)
    k = 7 * int(np.ptp(seq[:, 13]) > np.ptp(seq[:, 6]))
    n = np.arange(len(seq))
    x = seq.copy()
    if arm in ("clockwise", "counter"):
        # Offsetting wrist roll at the grip changes the orientation relative
        # to the transported object. Restore it before the release.
        r = np.clip(np.minimum((n - close + 300) / 300, (opening - n) / 300), 0.0, 1.0)
        x[:, k + 5] = np.clip(
            x[:, k + 5] + (0.30 if arm == "counter" else -0.30) * r * r * (3 - 2 * r), -2.094, 2.094
        )
    if arm == "stay":
        # Keep the aperture closed but start opening a little later.
        x[:, k + 6] = seq[np.where(n <= opening, n, np.maximum(n - 25, opening)), k + 6]
    if arm == "earlier":
        # Keep the approach fixed, release before settling fully.
        x[:, k + 6] = seq[np.where(n <= shut, n, np.minimum(n + 45, opened)), k + 6]
    if arm == "retain":
        # Hold the corrected grip until the arm has risen well clear of the desk.
        r = np.clip(np.minimum((n - close + 170) / 170, (opening - n) / 280), 0.0, 1.0)
        x = orig + (seq[shut] - orig[shut])[None, :] * (r * r * (3 - 2 * r))[:, None]
    return govern(x)


class Bounded(Parallax):
    def choose(self, state, mode):
        seq, info = super().choose(state, "front" if mode == "front" else "both")
        orig = super().choose(state, "select")[0] if mode == "retain" else seq
        plan = refine(seq, orig, mode)
        info.update(
            max_step=float(abs(np.diff(plan[:, JOINTS], axis=0)).max()),
            before=float(abs(np.diff(seq[:, JOINTS], axis=0)).max()),
            anchors=anchors(plan).tolist(),
        )
        return plan, info
