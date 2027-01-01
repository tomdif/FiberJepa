"""Map transfer without torques, fitting or environment steps in the target layout.

Use only unlabelled archive frames to estimate the scale of the new floor
texture and the permitted turns. Reuse the three frozen OGBench medium fits.
"""

import zipfile
from pathlib import Path

import numpy as np

from .omni_v12_ant_lane import Route
from .omni_v12_ant_rhythm import Vision, get_encoder
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_ogbench_cache import OUT

BASE = Path("scratch/v12_ogbench")
OUT_L = OUT.parent / "large_transfer"
PIN = "b19f7d64eb4a4e4af2e260bafe3f3accc5ec11d4e4a57d469c09eb2ba81a322f"


class NormalizedEye:
    def __init__(self, spec, reference):
        self.eye = Vision(spec)
        self.transform = np.linalg.solve(np.array(spec["slopes"]), np.array(reference["slopes"]))

    def __call__(self, x):
        return self.eye(x) @ self.transform


def prepare():
    from scipy.sparse.csgraph import connected_components

    path = BASE / "visual-antmaze-large-stitch-v0.npz"
    dst = BASE / "large_rgb_only.npz"
    OUT_L.mkdir(exist_ok=True, parents=True)
    reference = read(OUT / "dataset.json")["encoder"]
    if (OUT_L / "map.json").exists():
        assert read(OUT_L / "map.json")["sha"] == file_digest(dst)
        return
    assert file_digest(path) == PIN
    # Use one observation in five from across the training archive. The clip
    # order (including transitions between recordings) has no labels.
    with zipfile.ZipFile(path) as archive, archive.open("observations.npy") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, order, dtype = np.lib.format.read_array_header_1_0(f)
        assert shape == (1005000, 64, 64, 3) and not order and dtype == np.uint8
        partial = []
        for i in range(0, shape[0], 5000):
            x = np.frombuffer(f.read(5000 * 64 * 64 * 3), dtype=np.uint8).reshape(-1, 64, 64, 3)[::5]
            if i == 0:
                spec = get_encoder(x[::3].copy())
                print("new texture", spec, flush=True)
                eye = NormalizedEye(spec, reference)
            partial.append(np.stack([eye(im) for im in x]))
            if i % 200000 == 0:
                print("map", i, flush=True)
        assert f.read(1) == b""
    z = np.concatenate(partial)
    np.savez(dst, z=z)
    graph = Route(z)
    count = connected_components(graph.graph, directed=False)[0]
    info = dict(
        script=file_digest(Path(__file__)),
        sha=file_digest(dst),
        archive=PIN,
        field="observations",
        frames=len(z),
        reference=reference,
        spec=spec,
        components=int(count),
        pitch=float(graph.pitch),
        centers=len(graph.nodes),
        links=int(graph.graph.nnz // 2),
    )
    save_json(OUT_L / "map.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    prepare()
