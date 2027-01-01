"""Independent Reacher audit. Replay recorded actions without a controller."""

import argparse
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from omegaconf import OmegaConf

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_split import BASE, FILES, OUT, UP


def run(fit, method):
    import stable_worldmodel as swm
    import stable_worldmodel.envs  # noqa: F401

    cfg = OmegaConf.load(UP / "pfi/configs/eval/reacher.yaml")
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 200
    world = swm.World(**cfg.world, image_shape=(224, 224))
    env = world.envs.envs[0].unwrapped
    root = OUT / "reacher"
    plan = read(root / "panels.json")
    path = root / f"eval/{method}_{fit}"
    dest = root / f"turns_{method}_{fit}"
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
    with h5py.File(BASE / (FILES["reacher"] + ".h5")) as f:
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
                        int(f["episode_idx" if "episode_idx" in f else "ep_idx"][s]),
                        int(f["step_idx"][s]),
                        j,
                        int(f["ep_idx"][g]),
                        int(f["step_idx"][g]),
                    ]
                    target = f["qpos"][g]
                    env.reset(seed=int(75123 + seed * 50 + i))
                    env.set_state(qpos=f["qpos"][s], qvel=f["qvel"][s])
                    env.set_target_qpos(target_qpos=target)

                    def current():
                        return env.env.physics.data.qpos.copy()

                    xyz = [current()]
                    assert np.allclose(xyz[0], f["qpos"][s], atol=1e-6)
                    for a in r["actions"]:
                        env.step(np.array(a, dtype=np.float32))
                        xyz.append(current())
                    d = np.max(abs(np.stack(xyz) - target), axis=1)
                    hit = np.flatnonzero(d[1:] < 0.05) + 1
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
    p.add_argument("--method", default="harmonic")
    run(**vars(p.parse_args()))
