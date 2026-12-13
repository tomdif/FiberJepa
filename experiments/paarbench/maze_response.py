"""Estimate the source response in a pinned PAARBench checkout."""

from pathlib import Path

import torch


def fit(s, u):
    p, v = s.double().split(2, -1)
    x = torch.stack([u.double()[:, :-1].clamp(-1, 1), v[:, :-1].clamp(-5, 5)], -1)
    y = torch.stack([p.diff(dim=1), v[:, 1:]], -1)
    x, y = x.reshape(-1, 2), y.reshape(-1, 2)
    mask = torch.ones(len(x), dtype=torch.bool)
    for _ in range(4):
        w = torch.linalg.solve(x[mask].T @ x[mask], x[mask].T @ y[mask])
        err = (x @ w - y).norm(dim=1)
        mask = err <= 2 * err.median() + 1.0e-7
    return w


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path("data/point_maze_medium")
    s, u, length = [
        torch.load(folder / (k + ".pth"), map_location="cpu", weights_only=True)
        for k in ("states", "actions", "seq_lengths")
    ]
    if s.shape != (4000, 100, 4) or u.shape != (4000, 100, 2) or (length != 100).any():
        raise ValueError("Verify the source data manifest")
    print([[round(v, 8) for v in row] for row in fit(s, u).tolist()])
