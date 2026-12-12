"""Build a portable, interactive inspection report from the two development replays."""

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path("results/multi/octuple/diagnosis")
OUT = Path("reports/occlusion.html")


def rgba(frame):
    ok, png = cv2.imencode(".png", np.ascontiguousarray(frame[:, :, ::-1]))
    assert ok
    return "data:image/png;base64," + base64.b64encode(png).decode()


def case(path):
    root = path.parent
    trace = json.loads(path.read_text())
    folder = BASE / "fork" / str(trace["seed"])
    pre, post = [json.loads((folder / f"{kind}.json").read_text()) for kind in ["base", "memory"]]
    same = [
        "prefix_digest",
        "sim_digest",
        "view_digest",
        "arm_digest",
        "target_digest",
        "goal_view_digest",
    ]
    assert all(pre[k] == post[k] for k in same)
    assert not pre["success"] and post["success"]
    j = post["block"]
    frames = {}
    for key in ["base", "memory"]:
        f = np.load(folder / (key + ".npy"))
        assert hashlib.sha256(f[0].tobytes()).hexdigest() == pre["view_digest"]
        frames[key] = [rgba(im) for im in f]
    scans = trace["scans"]
    b = next(i for i, s in enumerate(scans) if s["step"] == post["prefix"])
    k = next(i for i, s in enumerate(scans) if s["missing_prob"][j] > 0.9)
    visible, hidden, pivot = scans[k - 1], scans[k], scans[b]
    moved = visible["block"]
    dist = np.linalg.norm(np.subtract(hidden["proj"][j], hidden["proj"][moved]))

    def read(s):
        return (
            "data:image/png;base64,"
            + base64.b64encode((root / ("step_%04d.png" % s["step"])).read_bytes()).decode()
        )

    return dict(
        seed=trace["seed"],
        prefix=post["prefix"],
        frames=frames,
        hit=post["steps"],
        wait=post["new_actions"],
        prior=read(visible),
        occluded=read(hidden),
        sensor=read(pivot),
        used=post["source"],
        approx=pre["source"],
        prediction=pivot["source_px"],
        pxBefore=visible["pixels"][j],
        pxAfter=hidden["pixels"][j],
        lost=hidden["step"],
        last=visible["step"],
        posBefore=visible["proj"][j],
        posAfter=hidden["proj"][j],
        posPivot=pivot["proj"][j],
        errorBefore=visible["error_mm"][j],
        errorAfter=pivot["source_error_mm"],
        centerGap=dist,
        prob=100 * pre["posterior_missing"],
        rest=1500 - post["prefix"],
        miss=post["grasp_misses"],
        color=["red", "blue", "orange", "green", "purple", "yellow", "magenta", "gray"][moved],
        digests={name: pre[name] for name in same},
        priorSteps=pre["new_actions"],
    )


if __name__ == "__main__":
    data = [case(f) for f in sorted((BASE / "dense0_s0_dev").glob("*/trace.json"))]
    assert len(data) == 2
    OUT.parent.mkdir(exist_ok=True, parents=True)
    template = Path("scripts/occlusion_template.html").read_text()
    OUT.write_text(template.replace("@@DATA@@", json.dumps(data, separators=(",", ":"))))
    print(OUT, OUT.stat().st_size)
