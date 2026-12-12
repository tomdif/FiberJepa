"""Replay a completed development run with a separate, offline observer.

The observer has access to reference poses for error analysis and to
recorded actions. It never supplies commands or corrections to a policy.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.evaluate import save_result
from fiber.multi.bench import NAMES, close, seed_for
from fiber.multi.large import make, project, register
from fiber.multi.policy import metric
from fiber.multi.scene import SceneReader, extract, masks


def replay(data, row, folder, save=True):
    n = data["policy"]["count"]
    idx, task = row["index"], row["task_id"]
    assert data["split"] == "dev" and row["seed"] == seed_for("dev", task, idx)
    seed = data["seed"]
    assert n in (4, 8)
    reader = SceneReader(f"models/dense_{seed}.pt", n)
    moves = {m["step"]: m for m in row["moves"]}
    assert len(moves) == len(row["moves"])
    actions = np.array(row["actions"], np.float32)
    assert hashlib.sha256(actions.tobytes()).hexdigest() == row["actions_sha256"]
    env = make(n)
    obs, info = env.reset(seed=row["seed"], options={"task_id": task, "render_goal": True})
    scans = []
    if save:
        folder.mkdir(exist_ok=True, parents=True)
        cv2.imwrite(str(folder / "goal.png"), info["goal_rendered"][:, :, ::-1])
    base = env.unwrapped
    true_goal = base._data.mocap_pos[base._cube_target_mocap_ids].copy()

    def positions():
        return metric(obs[19:].reshape(n, 9)[:, :3])

    path = []
    try:
        for i, a in enumerate(actions):
            now = positions()
            palm = metric(obs[12:15])
            path.append(np.vstack([palm, now]))
            if i in moves:
                item = moves[i]
                j = item["block"]
                im = base.render(camera="front_pixels")
                if save:
                    cv2.imwrite(str(folder / f"step_{i:04d}.png"), im[:, :, ::-1])
                u, angle, p, unc = reader.pose(im)
                x = reader.decode(im)[0]
                _, centers = extract(im, n)
                vis = masks(im, n)
                uv = project(now)
                pixels = []
                for k, mask in enumerate(vis):
                    yy, xx = np.nonzero(mask)
                    pixels.append(
                        int((((xx - uv[k, 0]) ** 2 + (yy + 121 - uv[k, 1]) ** 2) < 11**2).sum())
                    )
                true_gap = np.linalg.norm(now - true_goal, axis=1)
                src = np.array(item["source"])
                err = np.linalg.norm(x - now, axis=1)
                scans.append(
                    dict(
                        step=i,
                        block=j,
                        source=item["source"],
                        target=item["dest"],
                        arm=palm.tolist(),
                        truth=now.tolist(),
                        proj=uv.tolist(),
                        source_px=project(src).tolist(),
                        crop=centers.tolist(),
                        vision=x.tolist(),
                        uncertainty=unc.tolist(),
                        missing_prob=p[:, -1].tolist(),
                        pixels=pixels,
                        mask_area=[int(np.count_nonzero(v)) for v in vis],
                        error_mm=(err * 1000).tolist(),
                        source_error_mm=float(np.linalg.norm(src - now[j]) * 1000),
                        solved=(true_gap <= 0.04).tolist(),
                        reference_gap_mm=(true_gap * 1000).tolist(),
                        native=[bool(q) for q in base._compute_successes()],
                    )
                )
            obs, reward, term, trunc, info = env.step(a)
            if term or trunc:
                break
        assert (term or trunc) and i + 1 == len(actions)
        assert bool(info["success"]) == bool(row["success"]), "trajectory did not reproduce"
        path = np.stack(path + [np.vstack([metric(obs[12:15]), positions()])])
        for s, stop in zip(scans, [j["step"] for j in scans[1:]] + [len(actions)]):
            seg = path[s["step"] : stop + 1]
            j = s["block"] + 1
            s["duration"] = len(seg) - 1
            s["nearest_mm"] = float(1000 * np.linalg.norm(seg[:, 0] - seg[:, j], axis=1).min())
            s["max_lift_mm"] = float(1000 * (seg[:, j, 2].max() - seg[0, j, 2]))
            s["disturbed_mm"] = (1000 * np.linalg.norm(seg[-1, 1:] - seg[0, 1:], axis=1)).tolist()
        result = dict(
            seed=row["seed"],
            id=idx,
            task=task,
            actions_sha256=row["actions_sha256"],
            steps=len(actions),
            solved=bool(row["success"]),
            grasp_misses=row["grasp_misses"],
            goals=true_goal.tolist(),
            gap_from_goal_mm=(np.linalg.norm(positions() - true_goal, axis=1) * 1000).tolist(),
            final_ok=[bool(q) for q in base._compute_successes()],
            scans=scans,
        )
        if save:
            np.save(folder / "trajectory.npy", path)
            save_result(folder / "trace.json", result)
        return result
    finally:
        close(env)


if __name__ == "__main__":
    register()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--tag", default="dense0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", type=int, default=5)
    p.add_argument("--ids", type=int, nargs="+")
    args = p.parse_args()
    base = Path("results/multi") / NAMES[args.count]
    name = f"{args.tag}_s{args.seed}_dev"
    data = json.loads((base / (name + ".json")).read_text())
    for record in data["outcomes"]:
        if record["task_id"] != args.task:
            continue
        if args.ids is None and record["success"]:
            continue
        if args.ids is not None and record["index"] not in args.ids:
            continue
        dst = base / "diagnosis" / name / str(record["seed"])
        d = replay(data, record, dst)
        print(d["seed"], d["steps"], d["solved"], np.round(d["gap_from_goal_mm"], 1))
        for s in d["scans"]:
            print(
                s["step"],
                s["block"],
                sum(s["native"]),
                round(s["source_error_mm"], 2),
                s["pixels"][-1],
                round(s["error_mm"][-1], 2),
                round(s["missing_prob"][-1], 3),
                round(s["nearest_mm"], 1),
                round(s["max_lift_mm"], 1),
                flush=True,
            )
