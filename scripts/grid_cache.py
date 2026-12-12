"""Extract image locations and wall fields from the training episodes."""

import argparse
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from fiber.data import Archive
from fiber.grid import field, walls
from fiber.vision import observe


def grid_data(task, count=800):
    t = time.monotonic()
    if task == "tworoom":
        with Archive("tworoom") as d:
            ep = d.episodes
            omit = np.zeros(len(ep.lengths), bool)
            for seed in [0, 1, 42]:
                for n in [50, 100]:
                    omit[ep.ep[ep.public(n, seed, 100)]] = True
            chosen = ep.train[~omit[ep.train]][:count]
            path = d.path
            opt = np.load("data/tworoom.optical.npy")
    else:
        path = "data/hjepa/fourroom_tp35_d1.h5"
        # The HF card documents identical prefixes. Verify the overlap
        # with logged controls, then exclude all validation episodes.
        with h5py.File(path) as tr, h5py.File("data/hjepa/fourroom_tp35_d1_val.h5") as va:
            offset = len(va["ep_len"])
            n = len(va["action"])
            assert offset == 150 and np.allclose(tr["action"][:n], va["action"][:], equal_nan=True)
            assert count + offset <= len(tr["ep_len"])
        chosen = np.arange(offset, offset + count)
        opt = None
    z0, z1, act, field0, field1, ids = [], [], [], [], [], []
    with h5py.File(path) as f:
        offs = f["ep_offset"][:]
        length = f["ep_len"][:]
        actions = f["action"][:]
        for j, e in enumerate(np.sort(chosen)):
            l = offs[e]
            r = l + length[e]
            if opt is None:
                im = f["pixels"][l:r]
                x = observe("tworoom", im)
            else:
                im = np.stack([f["pixels"][l], f["pixels"][r - 1]])
                x = opt[l:r]
            grid = field(walls(im[0], im[-1]))
            a = actions[l : r - 1]
            xf, yf = np.rint(x).astype(int).T
            feats = grid[yf, xf]
            z0.append(x[:-1])
            z1.append(x[1:])
            field0.append(feats[:-1])
            field1.append(feats[1:])
            act.append(a)
            ids.append(e)
            if j % 100 == 0:
                print(task, j, "time", time.monotonic() - t, flush=True)
    np.savez(
        f"data/{task}.grid.npz",
        z=np.vstack(z0),
        next_z=np.vstack(z1),
        obs=np.vstack(field0),
        next_obs=np.vstack(field1),
        a=np.vstack(act),
        episodes=np.array(ids),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["fourroom", "tworoom"])
    p.add_argument("--count", type=int, default=800)
    args = p.parse_args()
    grid_data(args.task, args.count)
