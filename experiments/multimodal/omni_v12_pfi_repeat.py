"""Non-policy diagnostic of native prefix reproducibility.

Run two fresh instances without any controller. Compare actions, observation
bytes and simulator positions/velocities at the same command counts. No
measured state is available to a controller or training job.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from omegaconf import OmegaConf

from .omni_v12_cache import file_digest, save_json
from .omni_v12_hjepa_compare import image
from .omni_v12_pfi_eval import hash_pair, noise, pair_extract
from .omni_v12_pfi_split import BASE, FILES, OUT, UP, register, times


def state(env, task):
    if task == "pusht":
        a, b = env.agent, env.block
        return np.array(
            [*a.position, *a.velocity, *b.position, *b.velocity, b.angle, b.angular_velocity], float
        )
    d = env.env.physics.data if task == "reacher" else env._data
    return np.r_[d.qpos.copy(), d.qvel.copy()]


class Probe:
    def __init__(self, draws, task):
        self.u = draws
        self.task = task

    def reset(self):
        self.i = 0
        self.stats = {}

    def set_env(self, env):
        self.env = env.envs[0].unwrapped

    def get_action(self, info):
        t = self.i
        self.i += 1
        if t in [0, 3, 10]:
            x = image(info, "pixels")
            self.stats[t] = (hash_pair(x, image(info, "goal")), x, state(self.env, self.task))
        if t < 10:
            return self.u[t : t + 1]
        return np.zeros_like(self.u[:1])


def run(task):
    import stable_worldmodel as swm
    import stable_worldmodel.world.world as module

    cv2.setNumThreads(1)
    manifest, _ = register(task)
    cfg = OmegaConf.load(UP / f"pfi/configs/eval/{task}.yaml")
    h, budget, n = times(task, "p10")
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 2 * budget
    db = swm.data.HDF5Dataset(
        path=BASE / (FILES[task] + ".h5"), keys_to_cache=list(cfg.dataset.keys_to_cache)
    )
    call = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    eps = manifest["panels"][f"{h}_1"]["episodes"]
    t = manifest["panels"][f"{h}_1"]["starts"]
    out = OUT / task / "repeat_1.json"
    assert not out.exists()
    snapshots = []
    for j in range(2):
        w = swm.World(**cfg.world, image_shape=(224, 224))
        try:
            draws = noise(1, n, w.envs.action_space.shape[-1])
            store = []
            for i in range(50):
                probe = Probe(draws[:, i], task)
                w.set_policy(probe)
                probe.reset()
                expected = []
                with patch.object(
                    module,
                    "_extract_init_goal",
                    pair_extract(module._extract_init_goal, eps[i], t[i], expected),
                ):
                    w.evaluate(
                        dataset=db,
                        episodes_idx=[eps[i]],
                        start_steps=[t[i]],
                        goal_offset=h,
                        eval_budget=11,
                        callables=call,
                    )
                assert expected == [probe.stats[0][0]]
                store.append(probe.stats)
            snapshots.append(store)
        finally:
            w.close()
    rows = []
    for i, (a, b) in enumerate(zip(*snapshots, strict=True)):
        r = {}
        for t in sorted(set(a) | set(b)):
            if t not in a or t not in b:
                r[str(t)] = {"missing": True}
                continue
            u, v = a[t], b[t]
            change = abs(u[1].astype(float) - v[1])
            r[str(t)] = dict(
                hash=[u[0], v[0]],
                peak=float(change.max()),
                mean=float(change.mean()),
                over2=int((change > 2).sum()),
                state_linf=float(np.max(abs(u[2] - v[2]))),
            )
        rows.append(r)
    save_json(
        out,
        dict(
            rows=rows,
            task=task,
            source=file_digest(Path(__file__)),
            plan=file_digest(OUT / task / "panels.json"),
        ),
    )
    for t in ["0", "3", "10"]:
        q = [d[t] for d in rows if t in d and "missing" not in d[t]]
        print(
            task,
            t,
            len(q),
            {k: max(r[k] for r in q) for k in ["peak", "mean", "over2", "state_linf"]},
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["cube", "reacher", "pusht"], required=True)
    run(**vars(p.parse_args()))
