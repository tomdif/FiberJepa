"""Aim for a rate of travel and stop pushing when inertia can do the rest.
Evaluate feedback after free travel. Use a learned short horizon planner
when drag is high or the body heads away from its destination.
"""

from .omni_v12_landing import Landing, coast_factor


def norm(x):
    return x.norm().clamp_min(1e-5)


def unit(x):
    return x / norm(x)


class Meter(Landing):
    def start(self, x, g):
        super().start(x, g)
        self.mode = self.method
        self.method = "tap"
        self.displaced = False
        self.drag = 0.96
        self.samples = 0
        self.switch = False
        self.holdoff = 0
        self.first = 0

    def search(self, z):
        v, w = self.vel[2:4], self.old[2:4]
        left = 20 - self.i
        d = self.goal[2:4] - z[2:4]
        r = z[2:4] - z[:2]
        tip = unit(r)
        direct = unit(d)
        # Three consecutive samples are normally enough to distinguish drag.
        if norm(v) > 0.75 and not self.displaced:
            self.displaced = True
            self.first = self.i
        if norm(w) > 1.25 and self.displaced:
            ratio = float((w @ v) / (w @ w))
            if ratio < 0.45 and norm(v) < 0.65 * norm(w):
                self.switch = True
            if 0.5 < ratio < 1.075 and self.i >= self.first + 2:
                self.drag = (self.drag * (2 + self.samples) + min(0.992, ratio)) / (3 + self.samples)
                self.samples += 1
        if self.i > 8 and norm(v) < 0.85:
            self.switch = True
        if self.switch or (self.displaced and self.mode == "meter_mpc"):
            return super().search(z)
        if self.displaced and self.i == self.first:
            # Release stored motion in the tip before correcting.
            return -self.last * 0.35
        if self.displaced and self.i == self.first + 1:
            return self.last * 0.0
        if self.mode == "meter_fixed" and self.displaced:
            return self.last * 0.0
        remaining = max(1, left - 1)
        gain = max(1.0, coast_factor(remaining, self.drag))
        need = d / gain
        speed = float(norm(need))
        gap = need - v
        if self.displaced:
            if norm(gap) * gain < 10:
                return -0.29 * self.last
            if gap @ tip < 0.15 or norm(r) > 41:
                if self.mode == "meter_tap" or left < 6:
                    return super().search(z)
                # Shadow a faster object without adding more momentum
                return ((v + (norm(r) - 30).clamp(-4, 4) * tip) / 17.8).clamp(-0.88, 0.88)
            direct = unit(unit(gap) * 0.58 + unit(need) * 0.42)
            speed = float(norm(need)) + 0.32 * float(norm(gap))
        weight = {
            "meter_rate": 0.92,
            "meter_mpc": 0.97,
            "meter_tap": 0.91,
            "meter_fixed": 1.0,
            "meter_axis": 0.0,
        }[self.mode]
        vec = unit(weight * direct + (1 - weight) * tip)
        # Approach at the intended speed, avoiding a fast first impact.
        spd = min(0.80, max(0.10, speed / 17.8))
        return spd * vec
