"""Read-only independent Cube replay check. No learning or action selection.

Rebuild goal positions directly from the independent HDF5 target episode.
Replay the saved command stream in unwrapped MuJoCo. Record the complete
distance curve, including before the first command. No scores are fed back
to a policy and no new commands are added.
"""

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from omegaconf import OmegaConf

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_split import BASE, FILES, OUT, UP


def run(fit):
    import stable_worldmodel as swm
    import stable_worldmodel.envs  # noqa: F401

    cfg = OmegaConf.load(UP / "pfi/configs/eval/cube.yaml")
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 200
    world = swm.World(**cfg.world, image_shape=(224, 224))
    env = world.envs.envs[0].unwrapped
    root = OUT / "cube"
    plan = read(root / "panels.json")
    path = root / f"eval/carry_{fit}"
    dest = root / f"replay_{fit}"
    dest.mkdir(exist_ok=True)
    obj = Path(__file__)
    proof = dict(
        source=file_digest(obj), panel=file_digest(root / "panels.json"), run=file_digest(path / "plan.json")
    )
    lock = dest / "plan.json"
    if lock.exists():
        assert read(lock) == proof
    else:
        save_json(lock, proof)
    results = []
    with h5py.File(BASE / (FILES["cube"] + ".h5")) as f:
        try:
            for seed in range(1, 11):
                tab = plan["panels"][f"25_{seed}"]
                for i in range(50):
                    raw = path / f"cross_{seed:02}/case_{i:02}.json"
                    r = read(raw)
                    j = tab["permutation"][i]
                    s, g = tab["rows"][i], tab["rows"][j] + 25
                    assert r["query"] == [
                        seed,
                        i,
                        int(f["ep_idx"][s]),
                        int(f["step_idx"][s]),
                        j,
                        int(f["ep_idx"][g]),
                        int(f["step_idx"][g]),
                    ]
                    target = f["privileged_block_0_pos"][g]
                    assert np.allclose(target, f["qpos"][g][-7:-4], atol=1e-6)
                    env.reset(seed=int(321000 + seed * 50 + i))
                    env.set_state(qpos=f["qpos"][s], qvel=f["qvel"][s])
                    env.set_target_pos(
                        cube_id=0, target_pos=target, target_quat=f["privileged_block_0_quat"][g]
                    )

                    def current():
                        return env._data.joint("object_joint_0").qpos[:3].copy()

                    xyz = [current()]
                    assert np.allclose(xyz[0], f["privileged_block_0_pos"][s], atol=1e-6)
                    for a in r["actions"]:
                        env.step(np.array(a, dtype=np.float32))
                        xyz.append(current())
                    d = np.linalg.norm(np.stack(xyz) - target, axis=1)
                    hit = np.flatnonzero(d[1:] <= 0.04) + 1
                    first = int(hit[0]) if len(hit) else 0
                    expected = len(r["actions"]) if r["success"] else 0
                    results.append(
                        dict(
                            seed=seed,
                            trial=i,
                            record=file_digest(raw),
                            target=target.tolist(),
                            trajectory=np.stack(xyz).tolist(),
                            hit=first,
                            expected=expected,
                        )
                    )
                print(
                    stamp(),
                    seed,
                    len(results),
                    sum(q["hit"] > 0 for q in results),
                    sum(q["hit"] != q["expected"] for q in results),
                    flush=True,
                )
        finally:
            world.close()
    out = dest / "distances.json"
    if out.exists():
        assert read(out) == results
    else:
        save_json(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, default=3072)
    run(**vars(p.parse_args()))
