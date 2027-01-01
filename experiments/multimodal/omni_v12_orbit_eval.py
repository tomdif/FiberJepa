"""Development evaluator for local-frame models. All arms share the same goals and resets."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from . import omni_v12_orbit as orbit
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cross import sample
from .omni_v12_cycle import read
from .omni_v12_evaluate import panel, restore_start, run_episode, summarize
from .omni_v12_orbit import Body, basis, current, local, rotate, target
from .omni_v12_polar import DATA, POLAR, Harmonics


class Agent:
    def __init__(self, model, kind, commit=3):
        self.encoder = Harmonics(read(DATA / "motor_color.json"))
        self.kind = kind
        self.model = model.eval()
        self.commit = commit

    def encode(self, image):
        import cv2

        return self.encoder(
            torch.from_numpy(cv2.resize(image, (112, 112), interpolation=cv2.INTER_AREA))[None]
        )

    @torch.inference_mode()
    def reset(self, goal):
        self.goal = self.encode(goal)
        self.prev = torch.zeros(1, 3, 2)
        self.rng = torch.Generator().manual_seed(4401)
        self.last = None

    @torch.inference_mode()
    def decide(self, image):
        z = self.encode(image)
        if self.last is not None and z[0, 7] < 250:
            z[:, :2] = self.last[:, :2]
        self.last = z
        R = basis(z)
        pair = local(z, self.goal, R)
        now = current(pair, rotate(self.prev, R) * 5.0)
        include = float("self" in self.kind)
        goal = target(pair, torch.full((1, 1), include))
        h, enc = self.model.direct(now, goal)
        y = self.model.mean(h)
        if "flow" in self.kind or "best" in self.kind:
            n = 32 if "best" in self.kind else 1
            draws = torch.randn((n, 12), generator=self.rng)
            for j in range(8):
                draws += (
                    self.model.velocity(torch.cat([h.expand(n, -1), torch.full((n, 1), j / 8), draws], 1)) / 8
                )
            if n == 1:
                y = draws
            else:
                # Score near a goal by predicted translation and rotation.
                # Further away, prefer a coherent action mode to the mean.
                choices = torch.cat([y, draws], 0)
                crowd = torch.cdist(choices[:, :6], draws[:, :6]).median(1).values
                pred = self.model.predict(torch.cat([enc.expand(len(choices), -1), choices], 1)).view(
                    -1, 3, 6
                )
                d = pair[:, 1]
                a = (pair[:, 2] - torch.tensor([[1.0, 0.0]])) * 12
                miss = torch.cat([d - pred[:, -1, 2:4] * 2, a - pred[:, -1, 4:6] * 2], 1).norm(dim=-1)
                weight = 1.0 if torch.cat([d, a], 1).norm() < 8 else 0.24
                cost = miss * weight + crowd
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
    p.add_argument("--kinds", nargs="+", default=["direct", "self", "flow", "best"])
    evaluate(p.parse_args())
