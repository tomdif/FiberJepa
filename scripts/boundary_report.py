"""Use saved runs to compare an invisible target with a misread silhouette."""

import base64
import json
from pathlib import Path

ROOT = Path("results")


def encoded(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def standard():
    base = ROOT / "diagnostics" / "prospective" / "631357"
    views = []
    for key in ["covered0", "covered42", "covered3072"]:
        f = base / key
        r = json.loads((f / "summary.json").read_text())
        assert r["goal_pixels"] == 0 and r["goal"][1] > 527
        frames = [encoded(f / f"{i}.png") for i in range(len(r["motion"]) + 1)]
        trace = [r["start"][:2]] + [x[5:7] for x in r["motion"]]
        views.append(
            dict(
                paths=trace,
                frames=frames,
                metric=[[None] * 4] + [x[:4] for x in r["motion"]],
                at=r["first_hit"],
                seed=r["seed"],
                goal=r["goal"][:2],
            )
        )
    return dict(goal=encoded(base / "covered0" / "goal.png"), views=views)


def pro():
    base = ROOT / "pro/dev/study"
    data = []
    for key in ["dev0", "trim0"]:
        path = base / key
        r = json.loads((path / "audit.json").read_text())
        assert r["dev_task"] == 283
        frames = [encoded(path / f"{i}.png") for i in range(61)]
        data.append(dict(frames=frames, metric=[v[-2:] for v in r["path"][:61]], at=r["solved"]))
    return dict(goal=encoded(base / "dev0/goal.png"), views=data)


if __name__ == "__main__":
    source = Path("scripts/boundary_template.html").read_text()
    content = json.dumps(dict(standard=standard(), pro=pro()), separators=(",", ":"))
    result = source.replace("@@DATA@@", content)
    assert "data:image/png" in result
    Path("reports/boundaries.html").write_text(result)
