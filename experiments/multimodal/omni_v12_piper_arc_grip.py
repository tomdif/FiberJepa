"""Blend lift, swing and reach in joint space during simulated PiPER transport.
A longer residence in an imperfect grasp invites slip. Preserve the initial
squeeze and final approach, and test whether overlapping motions helps.
"""

import numpy as np

from .omni_v12_piper_govern import JOINTS, Bounded, govern
from .omni_v12_piper_grid import key
from .omni_v12_piper_phase import anchors

ARMS = ["both", "arc", "smooth", "level", "arc_level", "upright", "yaw"]


def smooth(x):
    r = np.clip(x, 0.0, 1.0)
    return r * r * (3 - 2 * r)


def revise(y, mode):
    if mode == "both":
        return y.copy()
    assert mode in ARMS
    _, _, closed, opening, _, _ = anchors(y)
    k = 7 * int(np.ptp(y[:, 13]) > np.ptp(y[:, 6]))
    x = y.copy()
    start = closed + 63
    stop = opening - 12
    if stop - start < 160:
        return x
    pre = x[start : stop + 1]
    if mode in ["arc", "smooth", "arc_level", "yaw"]:
        # The lowest shoulder command along the demonstration marks the
        # first high point. Spread the swing across rise and reach.
        i = np.argmin(pre[:, k + 1])
        hold = pre[i].copy()
        end = pre[-1]
        begin = pre[0]
        speed = 0.28 / 50 * (0.67 if mode == "smooth" else 0.94)
        # Respect the peak derivative 1.5 of each cubic.
        a = abs(hold - begin)
        b = abs(end - hold)
        a[k] = b[k] = 0.0
        rise = max(60, int(np.ceil(1.5 * max(a) / speed)))
        reach = max(80, int(np.ceil(1.5 * max(b) / speed)))
        total = max(rise + reach, int(np.ceil(1.5 * abs(end[k] - begin[k]) / speed / 0.66)))
        u = np.arange(total + 1)
        if total < len(pre) - 1:
            if mode == "yaw":
                seg = pre.copy()
                u = np.arange(len(seg))
                total = len(seg) - 1
            else:
                seg = (
                    begin
                    + smooth(u / rise)[:, None] * (hold - begin)
                    + smooth((u - rise) / (total - rise))[:, None] * (end - hold)
                )
            seg[:, k] = begin[k] + smooth((u / total - 0.17) / 0.66) * (end[k] - begin[k])
            x = np.concatenate([x[:start], seg, x[stop + 1 :]])
            stop = start + total
    if mode in ["level", "arc_level", "upright"]:
        # Parallel pitch joints approximately add when joint 4 is near
        # zero. Compensate while loaded, removing compensation before drop.
        t = np.arange(len(x))
        frac = 0.90 if mode == "upright" else 0.50
        tilt = x[:, k + 1] + x[:, k + 2]
        change = frac * np.clip(tilt[closed] - tilt, -0.44, 0.44)
        w = smooth((t - start) / 50) * smooth((stop - t) / max(80, 0.37 * (stop - start)))
        x[:, k + 4] = np.clip(x[:, k + 4] + w * change, -1.2217, 1.2217)
    x = govern(x)
    assert np.allclose(x[: closed + 1], y[: closed + 1]) and np.allclose(x[-1], y[-1], atol=1.0e-6)
    return x


class Arc(Bounded):
    def choose(self, state, mode):
        seq, info = super().choose(state, "both")
        plan = revise(seq, mode)
        info.update(
            original=key(seq),
            saved=len(seq) - len(plan),
            max_step=float(abs(np.diff(plan[:, JOINTS], axis=0)).max()),
            anchors=anchors(plan).tolist(),
        )
        return plan, info
