"""Inspect a first contact at physics frequency without changing any command."""

from __future__ import annotations

import argparse
from unittest.mock import patch

import numpy as np

from . import analysis, cameras, reference
from . import protocol as p
from . import seam_study as study
from . import visual_study as src

KEY = (6174731, 2, 2)
PAIR = (2, 7)


def separation(x, r, s):
    """Largest separating-axis gap for two oriented boxes, in physical units.

    r[i] is a 3x3 matrix whose columns are the local axes of box i.
    A small negative value gives the shallowest overlap. A positive
    value certifies a separating plane.
    """
    a, b = np.asarray(r).transpose(0, 2, 1)
    axes = np.vstack((a, b, np.cross(a[:, None], b[None, :]).reshape(-1, 3)))
    norm = np.linalg.norm(axes, axis=1)
    axes = axes[norm > 1e-10] / norm[norm > 1e-10, None]
    reach = np.abs(axes @ a.T) @ s[0] + np.abs(axes @ b.T) @ s[1]
    return float((np.abs(axes @ (x[0] - x[1])) - reach).max())


def inspect(env, d):
    import mujoco as mj

    b = env.unwrapped
    start, g = p.reset(env, 8, int(d["seed"]), KEY[1])
    np.testing.assert_array_equal(start, d["initial"])
    np.testing.assert_array_equal(g, d["goal"])
    original = mj.mj_step
    hits = []
    history = []

    def block(i):
        return b._data.joint(f"object_joint_{i}")

    def sampling(model, data, nstep):
        for k in range(nstep):
            before = block(2).qvel[:3].copy()
            original(model, data)
            dv = float(np.linalg.norm(block(2).qvel[:3] - before))
            if dv < 0.1:
                continue
            names = []
            for c in data.contact:
                pair = [model.body(model.geom_bodyid[j]).name for j in c.geom]
                if "object_2" in pair:
                    names.append(pair)
            for j, c in enumerate(data.contact):
                pair = [model.body(model.geom_bodyid[q]).name for q in c.geom]
                if sorted(pair) != ["object_2", "object_7"]:
                    continue
                ids = np.asarray(c.geom)
                p.check(
                    np.all(model.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX), "Different contact type"
                )
                xyz = data.geom_xpos[ids].copy()
                rot = data.geom_xmat[ids].copy().reshape(2, 3, 3)
                sizes = model.geom_size[ids].copy()
                force = np.empty(6)
                mj.mj_contactForce(model, data, j, force)
                hits.append(
                    dict(
                        command=command,
                        substep=k + 1,
                        dt=float(model.opt.timestep),
                        bodies=pair,
                        speed_change=dv,
                        reported_mm=float(c.dist * 1000),
                        normal_N=float(force[0]),
                        gap_mm=separation(xyz, rot, sizes) * 1000,
                        center_mm=float(np.linalg.norm(xyz[0] - xyz[1]) * 1000),
                        xyz=xyz.tolist(),
                        rotation=rot.tolist(),
                        half=sizes.tolist(),
                        contacts=names,
                    )
                )

    with patch.object(mj, "mj_step", sampling):
        for command, u in enumerate(d["actions"][:96], 1):
            x, _, _ = p.step(env, u.copy())
            if command % src.K == 0:
                np.testing.assert_array_equal(d["arm"][command // src.K], x[:19])
            history.append((p.positions(x)[list(PAIR)] * 100 + [425, 0, 0]).round(5).tolist())
    np.testing.assert_array_equal(p.positions(x), d["actual"][1])
    p.check(len(hits) >= 1, "No high velocity change")
    # Verify that splitting mj_step into single steps preserves the tape.
    p.reset(env, 8, int(d["seed"]), KEY[1])
    for command, u in enumerate(d["actions"][:96], 1):
        x, _, _ = p.step(env, u.copy())
        np.testing.assert_array_equal(
            (p.positions(x)[list(PAIR)] * 100 + [425, 0, 0]).round(5), history[command - 1]
        )
    return dict(hits=hits, history_mm=history, record=p.key(d["actions"]), seed=int(d["seed"]))


def run(write):
    study.verify()
    g, t, i = KEY
    env = cameras.camera_env(8)
    out = dict(key=list(KEY), pair=list(PAIR), arms={})
    try:
        p.reset(env, 8, 42, 1)
        for arm in study.ARMS:
            d = src.unpack(study.read(arm, g, t))[i]
            p.check(not d["solved"] and d["scan"][1] * src.K == 96, "Different run")
            trace = inspect(env, d)
            u = trace["hits"][0]
            print(
                arm,
                *(
                    u[k]
                    for k in (
                        "command",
                        "substep",
                        "reported_mm",
                        "gap_mm",
                        "normal_N",
                        "speed_change",
                    )
                ),
                flush=True,
            )
            out["arms"][arm] = trace
        controls = {}
        for label, a in (
            ("zero", [0, 0, 0, 0, 0]),
            ("up", [0, 0, 1, 0, 0]),
            ("down_close", [0, 0, -1, 0, 1]),
        ):
            x, _ = p.reset(env, 8, int(d["seed"]), t)
            np.testing.assert_array_equal(x, d["initial"])
            for _ in range(96):
                x, _, stop = p.step(env, np.array(a, np.float32))
                p.check(not stop, "Control ended early")
            controls[label] = dict(
                command=a,
                at96_mm=(p.positions(x)[list(PAIR)] * 100 + [425, 0, 0]).round(5).tolist(),
            )
        out["controls"] = controls
    finally:
        env.close()
    analysis.save(reference.DIR / "seam_contact.json", out, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
