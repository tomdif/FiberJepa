"""Generate a self-contained side-by-side report from the original PushT misses."""

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from scripts.explain_push import delta


def photo(im):
    ok, buf = cv2.imencode(".png", im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 7])
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def replay(db, record, seed):
    key = record["row"]
    env = make_env("pusht")
    seq = np.asarray(record["actions"], np.float32)
    padded = np.zeros((50, 2), np.float32)
    padded[: len(seq)] = seq
    assert hashlib.sha256(padded.tobytes()).hexdigest() == record["actions_sha256"]
    frames = []
    path = []
    try:
        db.configure(env, key, 25, seed)
        g = env.goal_state.copy()
        frames.append(photo(db.frames(np.array([key]))[0]))
        path.append(delta(env._get_obs(), g))
        for i, a in enumerate(seq):
            x, r, done, tr, info = env.step(a.astype(np.float64))
            assert not tr and done == bool(i + 1 == record["first_hit"])
            path.append(delta(x["state"], g))
            frames.append(photo(env.render()))
        assert len(frames) == 1 + (record["first_hit"] or 50)
    finally:
        close_env(env)
    err = np.asarray(path)
    k = int(1 + np.argmin(err[1:, 2:].max(1)))
    return dict(
        frames=frames,
        error=err.round(3).tolist(),
        hit=record["first_hit"],
        best=k,
        digest=record["actions_sha256"],
    )


def main():
    traces = sorted(Path("results/diagnostics/pusht").glob("*/*.json"))
    assert len(traces) == 11
    seen = []
    with Archive("pusht") as db:
        for f in traces:
            a = json.loads(f.read_text())
            assert a["identical_actions"]
            b = json.loads(Path(a["source"]).read_text())
            ev = b["eval_seed"]
            s = a["seed"]
            r = a["row"]
            i = next(i for i, e in enumerate(b["outcomes"]) if e["row"] == r)
            assert (
                not b["outcomes"][i]["success"]
                and b["outcomes"][i]["actions_sha256"] == a["actions_sha256"]
            )
            v2 = json.loads(Path(f"results/pusht/bridge_s{s}_official_e{ev}.json").read_text())
            u = v2["outcomes"][i]
            assert u["row"] == r
            legacy = replay(db, a, ev + i)
            assert np.allclose(
                np.array(legacy["error"])[1:], np.array(a["motion"])[:, :4], atol=0.00051
            )
            newer = replay(db, u, ev + i)
            goal = photo(db.frames(np.array([r + 25]))[0])
            seen.append(
                dict(
                    row=r,
                    episode=a["episode"],
                    start=a["start"],
                    seed=s,
                    mode=a["mode"],
                    old=legacy,
                    new=newer,
                    goal=goal,
                    pred=[v["error"] for v in a["pred"]],
                )
            )
            print(a["mode"], s, r, "old", legacy["best"], "new", newer["hit"], flush=True)
    assert sum(e["new"]["hit"] > 0 for e in seen if e["mode"] == "fiber") == 5
    seen.sort(
        key=lambda x: (
            x["mode"] != "fiber",
            x["row"] != 1676973,
            -x["new"]["hit"],
            x["row"],
            x["seed"],
        )
    )
    file = Path("reports/pusht_misses.html")
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(
        Path("scripts/push_template.html")
        .read_text()
        .replace("@@DATA@@", json.dumps(seen, separators=(",", ":")))
    )
    print(file, file.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
