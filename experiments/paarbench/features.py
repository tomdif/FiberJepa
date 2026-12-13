"""Read the optional PAARBench training split, never evaluation segments.

Create an offline development cache of visual tokens and pusher measurements
under the original preprocessor. This cache is local and is not a release asset.
Run from the upstream checkout after verifying DATASET_MANIFEST.json.
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("data/pushobj_multishape/train")
SETTINGS = ("pushobj_shape_shift", "pusht_visual_shift")
SEED = 448671


def rows(lengths):
    """Two 25-step views of each episode. Separate by episode before fitting."""
    rng = np.random.default_rng(SEED)
    train = np.ones(len(lengths), bool)
    train[rng.permutation(len(lengths))[: len(lengths) // 10]] = False
    starts = []
    for length in lengths:
        n = int(length) - 25
        if n < 1:
            raise ValueError("Short video")
        a, b = rng.integers([0, n // 2], [max(n // 2, 1), n])
        starts.append([a, b])
    return train, np.asarray(starts)


class Video:
    def __init__(self, starts, lengths):
        self.starts = starts
        self.lengths = lengths

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        from decord import VideoReader, bridge

        bridge.set_bridge("native")
        filename = ROOT / "obses" / f"episode_{i:03d}.mp4"
        reader = VideoReader(str(filename), num_threads=1)
        if len(reader) != self.lengths[i]:
            raise ValueError(f"Wrong episode alignment {i}")
        idx = self.starts[i, :, None] + np.arange(6) * 5
        unique, loc = np.unique(idx.reshape(-1), return_inverse=True)
        rgb = reader.get_batch(unique.tolist()).asnumpy()
        return i, rgb[loc.reshape(-1)]


def tensor(name):
    return torch.load(ROOT / (name + ".pth"), map_location="cpu", weights_only=True)


def checksum(f):
    h = hashlib.sha256()
    with f.open("rb") as out:
        for chunk in iter(lambda: out.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def collect(folder, limit, workers):
    from datasets.img_transforms import default_transform
    from datasets.pusht_dset import PROPRIO_MEAN, PROPRIO_STD
    from paarbench.world_model import load_world_model

    torch.set_num_threads(1)
    tic = time.monotonic()
    folder.mkdir(exist_ok=True, parents=True)
    files = [folder / (name + ".pt") for name in SETTINGS]
    if any(p.exists() for p in files):
        raise FileExistsError("Choose an empty cache directory")
    with (ROOT / "seq_lengths.pkl").open("rb") as f:
        lengths = pickle.load(f)
    if len(lengths) != 7200:
        raise ValueError("Verify benchmark training data first")
    train, starts = rows(lengths)
    n = len(lengths) if limit is None else limit
    # Never retain the block columns. Only agent readings are used.
    positions = tensor("states")[:n, :, :2].float().clone()
    sensor = torch.cat((positions, tensor("velocities")[:n].float()), -1)
    actions = tensor("rel_actions")[:n].float() / 100
    t = torch.as_tensor(starts[:n])[:, :, None] + torch.arange(26)
    episode = torch.arange(n)[:, None, None]
    raw = sensor[episode, t]
    u = actions[episode, t[:, :, :-1]]
    pv = (raw[:, :, ::5] - PROPRIO_MEAN) / PROPRIO_STD
    dataset = Video(starts[:n], lengths)
    iterator = torch.utils.data.DataLoader(
        dataset,
        batch_size=12,
        shuffle=False,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    )
    networks = [load_world_model(Path("checkpoints") / k, device="cuda") for k in SETTINGS]
    encoder = default_transform(224)
    entries = [[] for _ in networks]
    seen = 0
    offset = []
    for ids, rgb in iterator:
        size = len(ids)
        if not torch.equal(ids, torch.arange(seen, seen + size)):
            raise ValueError("Batch order")
        seen += size
        rgb = rgb.to("cuda").flatten(0, 1)
        # Sanity check video and readings using only the pusher's color.
        blue = (rgb[..., 2].float() - rgb[..., 0].float() > 70).float()
        axis = (torch.arange(224, device="cuda") + 0.5) * (512 / 224)
        location = (
            torch.stack([blue.sum(1) @ axis, blue.sum(2) @ axis], 1)
            / blue.sum((1, 2)).clamp_min(1)[:, None]
        )
        ref = raw[ids, :, ::5, :2].reshape(-1, 2).to("cuda")
        offset.append((location - ref).norm(dim=1).cpu())
        visual = encoder(rgb.permute(0, 3, 1, 2).float() / 255.0).view(-1, 6, 3, 224, 224)
        prop = pv[ids].reshape(-1, 6, 4).to("cuda")
        for net, cache in zip(networks, entries):
            z = net.encode_obs({"visual": visual, "proprio": prop})["visual"]
            if z.shape != (size * 2, 6, 1, 384) or not z.isfinite().all():
                raise ValueError(f"Unexpected visual tokens {z.shape}")
            cache.append(z.squeeze(2).cpu())
        if seen % 360 == 0 or seen == n:
            print("episodes", seen, round(time.monotonic() - tic, 1), flush=True)
    diff = torch.cat(offset)
    print(
        "pusher camera residual", diff.quantile(torch.tensor([0.5, 0.9, 0.99])).tolist(), flush=True
    )
    if diff.median() > 4.0:
        raise ValueError("Video calibration")
    for path, cache, key in zip(files, entries, SETTINGS):
        record = dict(
            z=torch.cat(cache),
            sensor=raw.flatten(0, 1),
            commands=u.flatten(0, 1),
            fit=torch.as_tensor(train[:n]).repeat_interleave(2),
            t=t[:, :, 0].flatten(),
            model=key,
            digest=checksum(Path("checkpoints") / key / "checkpoints/model_latest.pth"),
        )
        torch.save(record, path)
        print(key, record["z"].shape, int(record["fit"].sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    collect(**vars(p.parse_args()))
