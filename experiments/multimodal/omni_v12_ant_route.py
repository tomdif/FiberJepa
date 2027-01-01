"""Use transitions in training video to infer connected routes in the floor's visual coordinates.
The actor has no access to task identifiers, the maze, goal states or rewards.
Only the evaluator supplies the first and goal images and collects success.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from . import omni_v10_antmaze_local_gait_test as local
from . import omni_v12_ant_rhythm as rhythm
from . import omni_v12_ant_steering as steer
from .omni_v12_cache import file_digest, save_json


class Route:
    """Build edges only from observed local motion. Avoid rarely visited bins."""

    def __init__(self, z, width=5.0):
        bins, ids, count = np.unique(
            np.rint(z / width).astype(int), axis=0, return_inverse=True, return_counts=True
        )
        ids = ids.ravel()
        valid = np.linalg.norm(np.diff(z, axis=0), axis=1) < width * 1.6
        a, b = ids[:-1][valid], ids[1:][valid]
        keep = (a != b) & (count[a] >= 4) & (count[b] >= 4)
        edges = np.unique(np.sort(np.stack([a[keep], b[keep]], 1), axis=1), axis=0, return_counts=True)
        (i, j), freq = edges[0].T, edges[1]
        # Require a second observation of each passage to reduce reset shortcuts.
        a, b = i[freq >= 2], j[freq >= 2]
        nodes = np.stack([np.bincount(ids, x) / count for x in z.T], 1)
        length = np.linalg.norm(nodes[a] - nodes[b], axis=1)
        cost = length * (1 + 1.5 / np.sqrt(np.minimum(count[a], count[b])))
        g = coo_matrix((cost, (a, b)), shape=(len(bins),) * 2).tocsr()
        g = g + g.T
        _, labels = connected_components(g, directed=False)
        ok = labels == np.bincount(labels, weights=count).argmax()
        self.coverage = float(count[ok].sum() / len(z))
        self.graph = g[ok][:, ok]
        self.nodes = nodes[ok]
        self.tree = cKDTree(self.nodes)

    def locate(self, z):
        return int(self.tree.query(z)[1])

    def focus(self, goal):
        self.goal = goal
        self.end = self.locate(goal)
        self.distance, self.pred = dijkstra(self.graph, indices=self.end, return_predecessors=True)

    def guide(self, z, ahead=30):
        first = i = self.locate(z)
        while i != self.end and self.distance[first] - self.distance[i] < ahead:
            i = int(self.pred[i])
        return (self.goal if i == self.end else self.nodes[i]), float(self.distance[first])


class Gait(steer.Servo):
    """Maintain estimated orientation across milestones."""

    def decide(self, image, goal):
        if self.t >= 96:
            self.t = 0
            self.begin = 0
            self.which = None
            self.history = []
        return super().decide(image, goal)


def setup(base, out, rgb):
    spec = json.loads((base / "plan.json").read_text())
    assert spec["source"] == file_digest(Path(rhythm.__file__))
    bank = rhythm.actions(spec["seed"], spec["size"], 1000)
    assert hashlib.sha256(bank[:, :100].tobytes()).hexdigest() == spec["bank_hash"]
    eye = rhythm.Vision(spec["encoder"])
    files = sorted((base / "replay").glob("gait_*.json"))
    assert len(files) == spec["size"]
    means, spread = rhythm.fit([json.loads(p.read_text()) for p in files])
    path = out / "video.npz"
    if not path.exists():
        frames = np.load(rgb, mmap_mode="r")[:80000]
        z = np.stack([eye(x) for x in frames])
        np.savez(path, z=z, digest=hashlib.sha256(memoryview(frames)).hexdigest())
    with np.load(path) as r:
        graph = Route(r["z"])
    print("connected", graph.coverage, len(graph.nodes), flush=True)
    return graph, eye, bank, means, spread


def test(a):
    import ogbench

    a.out.mkdir(exist_ok=True, parents=True)
    graph, eye, bank, means, spread = setup(a.base, a.out, a.rgb)
    spec = dict(
        actor=file_digest(Path(__file__)),
        servo=file_digest(Path(steer.__file__)),
        video=file_digest(a.out / "video.npz"),
        plan=file_digest(a.base / "plan.json"),
        horizon=1000,
        seed=a.seed,
        reps=a.reps,
        ahead=a.ahead,
    )
    plan = a.out / "route_plan.json"
    if plan.exists() and json.loads(plan.read_text()) != spec:
        raise ValueError("protocol changed")
    save_json(plan, spec)
    env = ogbench.make_env_and_datasets(local.ENV_NAME, env_only=True)
    try:
        for rep in range(a.reps):
            for task in range(1, 6):
                seed = a.seed + task * 100 + rep
                path = a.out / f"route_{task}_{seed}.json"
                if path.exists():
                    continue
                # Reset seeding is part of evaluation only.
                np.random.seed(seed)
                env.action_space.seed(seed)
                obs, info = env.reset(seed=seed, options={"task_id": task})
                goal = info["goal"]
                actor = Gait(eye, bank, means, spread, "heading")
                graph.focus(eye(goal))
                hist = []
                for t in range(1000):
                    z = eye(obs)
                    target, d = graph.guide(z, a.ahead)
                    u = actor.decide(obs, target)
                    if t % 8 == 0:
                        hist.append(dict(t=t, z=z.tolist(), target=target.tolist(), dist=d, gait=actor.which))
                    obs, _, term, trunc, info = env.step(u)
                    if term or trunc or info["success"]:
                        break
                win = int(info["success"])
                save_json(
                    path,
                    dict(
                        task=task, seed=seed, success=win, steps=t + 1, goal=graph.goal.tolist(), trace=hist
                    ),
                )
                print(
                    task,
                    seed,
                    win,
                    t + 1,
                    "dist",
                    np.round([hist[0]["dist"], min(x["dist"] for x in hist), hist[-1]["dist"]], 1),
                    flush=True,
                )
    finally:
        for x in tuple(vars(env.unwrapped).values()):
            if type(x).__name__ == "Renderer" and hasattr(x, "close"):
                x.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    root = Path("results/multimodal/omni_v12/ant")
    p.add_argument("--base", type=Path, default=root / "rhythm_dev")
    p.add_argument("--out", type=Path, default=root / "route_dev")
    p.add_argument("--rgb", type=Path, default=Path("/root/jepa-lab/data/hjepa/ant_train/rgb5.npy"))
    p.add_argument("--seed", type=int, default=805000)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--ahead", type=float, default=32)
    test(p.parse_args())
