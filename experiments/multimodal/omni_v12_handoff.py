"""Contact staging from replay in the object's coordinate frame.

Estimate an achievable pusher end condition for a given object displacement.
Pool neighborhoods of recorded relative motions. Translate and rotate the
endpoint into the test image's implicit frame. Status comes from RGB alone.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import omni_v12_orbit as orbit
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cross import sample
from .omni_v12_cycle import read
from .omni_v12_evaluate import panel, restore_start, run_episode, summarize
from .omni_v12_orbit import Body, basis, current, local, rotate, target
from .omni_v12_orbit_eval import Agent as Parent
from .omni_v12_polar import DATA, POLAR, STATES


class Links:
    def __init__(self):
        assert file_digest(STATES) == read(POLAR / "moments.json")["sha256"]
        data = np.load(STATES)
        z = torch.from_numpy(data["z"])
        start = torch.arange(len(z))
        end = torch.from_numpy(np.cumsum(data["lengths"]))
        remaining = end[torch.searchsorted(end, start, right=True)] - start - 1
        rows = []
        for gap in (12, 22, 32, 46, 64):
            t = start[::4]
            t = t[remaining[t] >= gap]
            a = z[t]
            b = z[t + gap]
            fields = local(a, b, basis(a))
            valid = (a[:, 7] > 400) & (b[:, 7] > 400) & (a[:, 6] > 260) & (b[:, 6] > 260)
            v = fields[valid].numpy()
            rows.append(v)
        data = np.concatenate(rows)
        self.p = data
        # Include current pusher offset to favor a reachable side for contact.
        coords = np.concatenate([data[:, 1], 12 * data[:, 2], 0.45 * data[:, 0]], 1)
        self.tree = cKDTree(coords)
        self.free = cKDTree(coords[:, :4])

    def infer(self, pair, free=False):
        x = pair[0].numpy()
        angle = float(np.arctan2(x[2, 1], x[2, 0]))
        # Truncate to a local motion before inferring the contact condition.
        scale = min(1.0, 18 / max(np.hypot(np.linalg.norm(x[1]), 10 * angle), 0.1))
        code = np.r_[x[1] * scale, 12 * np.cos(angle * scale), 12 * np.sin(angle * scale), 0.45 * x[0]]
        if free:
            dist, ids = self.free.query(code[:4], k=48)
        else:
            dist, ids = self.tree.query(code, k=48)
        neighbors = self.p[ids]
        start = neighbors[:, 0]
        finish = neighbors[:, 3]
        # A medoid avoids averaging mutually exclusive approach sides.
        scatter = np.minimum(16, np.linalg.norm(finish[:, None] - finish[None], axis=2)).mean(1)
        best = (dist + 0.75 * scatter + 0.1 * np.minimum(30, np.linalg.norm(start - x[0], axis=1))).argmin()
        out = pair.clone()
        out[0, 1] = torch.from_numpy(code[:2])
        out[0, 2] = torch.from_numpy(code[2:4] / 12)
        out[0, 3] = torch.from_numpy(finish[best])
        return out


class Agent(Parent):
    def __init__(self, m, kind, commit):
        super().__init__(m, kind, commit)
        self.replay = Links()

    def reset(self, goal):
        super().reset(goal)
        self.record = []
        self.proxy = None

    @torch.inference_mode()
    def decide(self, image):
        z = self.encode(image)
        if self.last is not None and z[0, 7] < 250:
            z[:, :2] = self.last[:, :2]
        self.last = z
        R = basis(z)
        pair = local(z, self.goal, R)
        now = current(pair, rotate(self.prev, R) * 5)
        err = float(torch.cat([pair[0, 1], 12 * (pair[0, 2] - torch.tensor([1.0, 0.0]))]).norm())
        self.record.append(err)
        step = len(self.record) - 1
        if step == 0 or step % 4 == 0:
            stalled = step >= 4 and min(self.record[-3:]) > self.record[-5] - 1.8
            self.retarget = self.kind == "stage" or self.kind == "modes" or stalled
            self.recover = stalled
        if self.retarget:
            if self.proxy is None or step % 4 == 0:
                self.proxy = self.replay.infer(pair, self.recover)[0, 3].clone()
            pair = self.replay.infer(pair, False)
            pair[0, 3] = self.proxy
        h, enc = self.model.direct(now, target(pair, torch.ones(1, 1)))
        y = self.model.mean(h)
        if self.kind in ("modes", "recover") and self.recover:
            draws = torch.randn((16, 12), generator=self.rng)
            for j in range(6):
                draws += (
                    self.model.velocity(torch.cat([h.expand(16, -1), torch.full((16, 1), j / 6), draws], 1))
                    / 6
                )
            choices = torch.cat([y, draws], 0)
            pred = self.model.predict(torch.cat([enc.expand(len(choices), -1), choices], 1)).view(-1, 3, 6)
            endpoint = pred[:, -1]
            miss = torch.cat(
                [
                    pair[:, 1] - 2 * endpoint[:, 2:4],
                    (pair[:, 2] - torch.tensor([[1.0, 0.0]])) * 12 - 2 * endpoint[:, 4:6],
                ],
                1,
            ).norm(dim=-1)
            cost = miss + 0.10 * (pair[:, 1] + pair[:, 3] - pair[:, 0] - 6 * endpoint[:, :2]).norm(dim=-1)
            y = choices[cost.argmin()][None]
        u = rotate(y.reshape(1, 6, 2) / 5, R.transpose(1, 2)).clamp(-1, 1)[:, : self.commit]
        self.prev = torch.cat([self.prev, u], 1)[:, -3:]
        if not torch.isfinite(u).all():
            raise ValueError("nonfinite action")
        return u[0].numpy()


def evaluate(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    idx = read(DATA / "index.json")
    parts = _import_clear_lewm(Path("scratch/CLEAR-LeWM"))
    src = Path("scratch/CLEAR-LeWM/manifests/v0.9/pusht/strict-seed0-n100.json")
    assert file_digest(src) == idx["manifest_digests"][src.name]
    ck = POLAR / a.name / "weights.pt"
    info = read(ck.parent / "done.json")
    assert file_digest(ck) == info["sha"] and file_digest(Path(orbit.__file__)) == info["source"]
    m = Body()
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["state"])
    db = Archive("pusht", root=Path("/root/jepa-lab/data"))
    mod = parts[2].PROTOCOLS["moderate"]
    try:
        strict, pairs = panel(db, parts, parts[1].load_manifest(src), "dev", idx["splits"]["dev"], 0)
        groups = sample(idx, db, "dev", parts, mod, 64)
        groups["short"] = pairs[:96]
        for kind in a.kinds:
            env = make_env("pusht")
            actor = Agent(m, kind, a.commit)
            dest = ck.parent / f"dev_{kind}_{a.commit}"
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                source=file_digest(Path(__file__)), model=info["sha"], k=kind, commit=a.commit, pairs=groups
            )
            cfg = dest / "plan.json"
            if cfg.exists() and read(cfg) != receipt:
                raise ValueError("changed protocol")
            save_json(cfg, receipt)
            totals = {}
            for group, rows in groups.items():
                # Recreate the environment to remove any success wrapper before switching criteria.
                close_env(env)
                env = make_env("pusht")
                shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
                parts[3]._install_task_success(shim, "pusht", strict if group == "short" else mod)
                scores = []
                for j, row in enumerate(rows):
                    f = dest / f"{group}_{j:03}.json"
                    if f.exists():
                        r = read(f)
                    else:
                        seed = j + dict(short=0, cross=550000, h75=551000)[group]
                        view, goal, key = restore_start(db, env, row, seed, dest, _configure_pair)
                        r = run_episode(
                            view, env, goal, actor, dict(short=50, cross=100, h75=110)[group], "pusht"
                        )
                        r.update(pair=row, identity=key, seed=seed)
                        save_json(f, r)
                    assert r["pair"] == row
                    scores.append(r)
                totals[group] = summarize(scores)
                print(a.name, kind, group, totals[group], flush=True)
            save_json(dest / "results.json", totals)
            close_env(env)
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="moving_s0")
    p.add_argument("--commit", type=int, default=3)
    p.add_argument("--kinds", nargs="+", default=["adapt", "recover", "stage", "modes"])
    evaluate(p.parse_args())
