"""Freeze one contiguous visual window per validation episode. No state inputs."""

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from .omni_v12_cache import file_digest, save_json


def sample():
    tasks = dict(fourroom="fourroom_tp35_d1.h5", ant="visual_antmaze_medium_explore_stitch_train.h5")
    dest = Path("scratch/v12_expansion")
    meta = Path("results/multimodal/omni_v12/expansion")
    dest.mkdir(exist_ok=True, parents=True)
    meta.mkdir(exist_ok=True, parents=True)
    for name, file in tasks.items():
        source = Path("/root/jepa-lab/data/hjepa") / file
        out = dest / f"{name}.npz"
        plan = meta / f"{name}.json"
        assert not out.exists() and not plan.exists()
        rg = np.random.default_rng(11603481)
        with h5py.File(source, "r") as db:
            lengths = db["ep_len"][:]
            all_ids = rg.choice(len(lengths), 480, replace=False)
            ids = np.concatenate([np.sort(all_ids[:384]), np.sort(all_ids[384:])])
            offsets = np.array([rg.integers(lengths[i] - 40) for i in ids])
            rgb = []
            commands = []
            for e, b in zip(ids, offsets, strict=True):
                k = int(db["ep_offset"][e] + b)
                assert np.all(db["ep_idx"][k : k + 41] == db["ep_idx"][k])
                np.testing.assert_array_equal(db["step_idx"][k : k + 41], b + np.arange(41))
                rgb.append(db["pixels"][k : k + 41 : 4])
                commands.append(db["action"][k : k + 40].reshape(10, 4, -1))
        u = np.stack(commands)
        x = np.stack(rgb)
        assert u.shape[:3] == (480, 10, 4) and np.isfinite(u).all() and 0 < u.shape[-1] <= 8
        assert x.shape[:2] == (480, 11) and x.dtype == np.uint8
        np.savez_compressed(out, rgb=x, commands=u, episode=ids, offset=offsets)
        save_json(
            plan,
            dict(
                code=file_digest(Path(__file__)),
                seed=11603481,
                source=file_digest(source),
                ids=ids.tolist(),
                starts=offsets.tolist(),
                lengths=lengths.tolist(),
                shape=list(x.shape),
                axes=u.shape[-1],
                training=384,
                reserve=96,
                criterion="Draw from the train archive only. The first 384 recordings may be used only for the later nine-source experiment. Keep the last 96 separate as new evaluation episodes for the seven and nine-source comparison. Neither partition may share a recording within this file.",
                outside=int((np.abs(u) > 1.0).sum()),
                sha=file_digest(out),
            ),
        )
        print(name, x.shape, u.shape, out.stat().st_size, flush=True)


if __name__ == "__main__":
    sample()
