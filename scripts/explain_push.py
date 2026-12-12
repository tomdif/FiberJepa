"""Post hoc PushT failure audit. Reconstruct original actions and require exact hashes.

Only the scorer handles simulator positions, threshold tests or contact flags.
Never use this to train the controller or select per-instance fixes.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, sha, solve_batch
from fiber.push import PushPolicy, frame_loss, load


class Logged(PushPolicy):
    def plan(self, z, g, hist):
        a = super().plan(z, g, hist)
        y = self.net.rollout(z, hist, a)
        pos, ang = frame_loss(y, g)
        hand = torch.linalg.norm(y[:, :2] - g[:, :2], dim=-1)
        pred = torch.stack(
            [
                hand,
                pos.sqrt(),
                (hand.square() + pos).sqrt(),
                (ang.sqrt() * 0.5).clamp(max=1).asin() * 360 / torch.pi,
            ],
            1,
        )
        self.record.append(tuple(t.cpu().numpy() for t in (z, g, y, pred)))
        return a


def delta(y, g):
    pos = y[:4] - g[:4]
    return np.array(
        [
            np.linalg.norm(pos[:2]),
            np.linalg.norm(pos[2:]),
            np.linalg.norm(pos),
            np.rad2deg(abs(math.remainder(y[4] - g[4], 2 * math.pi))),
        ]
    )


def measured(db, rec, seed, frames):
    row = rec["row"]
    folder = Path("scratch/tracepush") / str(row)
    if frames:
        folder.mkdir(exist_ok=True, parents=True)
    env = make_env("pusht")
    actions = np.array(rec["actions"], np.float32)
    assert hashlib.sha256(actions.tobytes()).hexdigest() == rec["actions_sha256"]
    try:
        db.configure(env, row, 25, seed)
        goal = env.goal_state.copy()
        log = []
        if frames:
            cv2.imwrite(str(folder / "goal.png"), db.frames(np.array([row + 25]))[0, :, :, ::-1])
            cv2.imwrite(str(folder / "original.png"), db.frames(np.array([row]))[0, :, :, ::-1])
        for i, a in enumerate(actions):
            obs, _, done, truncated, info = env.step(a.astype(np.float64))
            y = obs["state"]
            diff = delta(y, goal)
            log.append([*diff, int(env.n_contact_points)])
            assert done == (diff[2] < 20 and diff[3] < 20)
            assert not done or len(actions) == i + 1
            if frames:
                cv2.imwrite(str(folder / f"{i + 1:02}.png"), env.render()[:, :, ::-1])
        rows = np.array(log)
        best = int(np.argmin(np.maximum(rows[:, 2], rows[:, 3])))
        return dict(motion=rows.tolist(), closest=best + 1, goal=goal.tolist())
    finally:
        close_env(env)


@torch.inference_mode()
def audit(file, db, device, frames):
    d = json.loads(file.read_text())
    tag = d["policy"]["mode"]
    seed = d["policy"]["seed"]
    model = f"models/push_{seed}.pt"
    assert sha(model) == d["policy"]["ckpt"]
    rows = d["outcomes"]
    policy = Logged(
        load(model, device),
        **{
            k: d["policy"][k]
            for k in ("mode", "n", "iters", "edge", "startup", "penalty", "bound", "slack")
        },
        seed=d["policy"]["search_seed"],
    )
    for off in range(0, len(rows), d["batch"]):
        sub = rows[off : off + d["batch"]]
        if all(r["success"] for r in sub):
            continue
        policy.record = []
        idx = np.array([r["row"] for r in sub])
        logs, _ = solve_batch(policy, db, idx, d["eval_seed"] + off, 25, 50, 25, d["history"], True)
        j = -1
        for i, (r, trace) in enumerate(zip(sub, logs)):
            if trace["first_hit"] == 0 or trace["first_hit"] > 25:
                j += 1
            if r["success"]:
                continue
            ok = trace["actions_sha256"] == r["actions_sha256"]
            if not ok:
                print("MISMATCH", file, r["row"], trace["first_hit"], flush=True)
                continue
            assert trace["first_hit"] == 0 and len(trace["actions"]) == 50
            folder = Path("results/diagnostics/pusht") / tag / f"{seed}_{r['row']}.json"
            extra = measured(db, trace, d["eval_seed"] + off + i, frames and tag == "fiber")
            pred = []
            for b, at in zip(policy.record, [i, j]):
                z, g, y, q = (t[at] for t in b)
                pred.append(
                    dict(now=z.tolist(), target=g.tolist(), expected=y.tolist(), error=q.tolist())
                )
            record = dict(
                source=str(file),
                seed=seed,
                mode=tag,
                identical_actions=True,
                pred=pred,
                **extra,
                **trace,
            )
            save_result(folder, record)
            m = np.array(extra["motion"])
            k = extra["closest"]
            print(
                tag,
                seed,
                r["row"],
                "predpx",
                np.array([v["error"] for v in pred])[:, 2:].round(1).flatten(),
                "25",
                m[24, :4].round(1),
                "50",
                m[49, :4].round(1),
                "best",
                k,
                m[k - 1, :4].round(1),
                "contact",
                (1 + np.flatnonzero(m[:, 4])).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="mps")
    p.add_argument("--frames", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    with Archive("pusht") as db:
        for tag in ["fiber", "unprojected"]:
            for file in sorted(Path("results/pusht").glob(f"{tag}_s*_official_e*.json")):
                audit(file, db, args.device, args.frames)
