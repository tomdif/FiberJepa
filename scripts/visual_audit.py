"""Export exact RGB observations of the development failure for a static local study."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from jepa_dojo.pusht_pro import grade
from jepa_dojo.pusht_pro import tasks as T
from jepa_dojo.pusht_pro.render import Renderer

from fiber.evaluate import save_result, sha
from fiber.pro.optics import Moments

ROOT = Path("results/pro/dev")


@torch.no_grad()
def audit(key, idx):
    info = json.loads((ROOT / f"{key}_audit.json").read_text())
    path = ROOT / f"{key}_sensors.npz"
    assert info["redone"] and info["trace_sha"] == sha(path)
    v = np.load(path)
    commands = torch.tensor(v["records"][..., 15:17], device="cuda").contiguous()
    d = ROOT / "study" / key
    d.mkdir(exist_ok=True, parents=True)
    task, sig = grade.task_set("dev", 500)
    assert sig == info["score"]["task_set"]
    sim = grade.make_sim(500, "cuda", "warp")
    r = Renderer(224, device="cuda")
    x = task["start_pusher"].cuda()
    y = task["start_block"].cuda()
    v = torch.zeros_like(x)
    g = task["goal_block"].cuda()
    judge = T.Judge(g)
    img = r.render(task["goal_pusher"][idx : idx + 1].cuda(), g[idx : idx + 1])
    cv2.imwrite(str(d / "goal.png"), img[0].cpu().numpy()[:, :, ::-1])

    def angle(x):
        return float(x.rad2deg().remainder(360.0))

    def estimate(trim):
        z = Moments("cuda", trim=trim)(img)[0]
        return angle(torch.atan2(z[5], z[4]))

    target_angle = angle(g[idx, 2])
    poses = []

    def add():
        gap, yaw = T.pose_error(y[idx : idx + 1], g[idx : idx + 1], judge.sim)
        poses.append([*x[idx].tolist(), *y[idx].tolist(), float(gap[0]), float(yaw[0].rad2deg())])

    add()
    for a in commands:
        x, v, y = sim.step(x, v, y, torch.where(judge.solved[:, None], 0.0, a))
        judge.update(y)
        add()
    assert judge.solved_at.tolist() == info["at"]
    length = info["at"][idx]
    data = dict(
        dev_task=idx,
        goal=g[idx].tolist(),
        angle=target_angle,
        raw=estimate(0),
        revised=estimate(42),
        path=poses,
        solved=length,
        signature=sig,
        actions=info["trace_sha"],
    )
    save_result(d / "audit.json", data)
    print(key, length, target_angle, data["raw"], data["revised"], "final", poses[-1][-2:])
    p = torch.tensor(poses, device="cuda")
    frames = r.render(p[:, :2], p[:, 2:5])
    for i, frame in enumerate(frames.cpu().numpy()):
        cv2.imwrite(str(d / f"{i}.png"), frame[:, :, ::-1])


if __name__ == "__main__":
    torch.set_num_threads(2)
    report = json.loads((ROOT / "dev0_audit.json").read_text())
    assert len(report["misses"]) == 1
    for root in ["dev0", "trim0"]:
        audit(root, report["misses"][0])
