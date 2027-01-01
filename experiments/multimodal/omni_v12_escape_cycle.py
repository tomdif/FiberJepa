"""Intervene on a visual or motor fixed point without any task identifier."""

import numpy as np

SEED = 25063291
KINDS = ("loop", "undo")
HISTORY = 5
LENGTH = 4


def stuck(images, commands):
    """Test at the next decision with a history of *executed* commands."""
    if len(images) < 4 or len(commands) < HISTORY:
        return False, False
    x = np.asarray(commands[-HISTORY:], dtype=np.float64)
    assert x.ndim == 3 and x.shape[1] == LENGTH
    same = all(s == images[-1] for s in images[-4:-1])
    power = (x[1:] ** 2).mean((1, 2))
    change = (np.diff(x, axis=0) ** 2).mean((1, 2))
    repeat = ((power > 0.01) & (change <= 0.01 * power)).all()
    return bool(same), bool(repeat)


def excitation(axes, index, mode):
    # Two four-command blocks, exactly the same controls and energy.
    # The loop visits the opposite corner. The comparison retraces.
    assert 1 <= axes <= 8 and mode in KINDS
    u, v = np.random.default_rng([SEED, index]).uniform(-1.0, 1.0, (2, 8)).astype(np.float32)[:, :axes]
    third, fourth = (-u, -v) if mode == "loop" else (-v, -u)
    return np.stack((u, v, third, fourth)).repeat(2, 0).reshape(2, 4, axes)


class Recovery:
    """Call only after the entire previous block has executed."""

    def __init__(self, mode, axes):
        assert mode in KINDS
        self.mode = mode
        self.axes = axes
        self.images = []
        self.cmds = []
        self.records = []
        self.index = 0
        self.pending = None

    def block(self, frame_key, policy):
        if self.pending is not None:
            result = self.pending
            self.pending = None
            self.cmds.clear()
            self.images.clear()
        else:
            self.images.append(frame_key)
            visual, action = stuck(self.images, self.cmds)
            if visual or action:
                self.records.append(dict(step=self.index * 4, image=visual, action=action))
                result, self.pending = excitation(self.axes, len(self.records) - 1, self.mode)
            else:
                result = policy()
                self.cmds.append(result.copy())
                self.cmds = self.cmds[-HISTORY:]
                self.images = self.images[-HISTORY:]
        self.index += 1
        return result
