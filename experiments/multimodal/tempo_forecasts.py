"""Predict movement fractions and command scores without reading a target code."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from ..packing import protocol as p
from . import tempo_capture as data
from . import tempo_detail as detail
from . import tempo_lock as lock
from . import tempo_rate as rate
from . import tempo_request as lang
from . import tempo_words as words

ROOT = data.ROOT / "answers"
MAP = {
    "joint": ("wrist", "video"),
    "video": ("video",),
    "pixels": ("pixels",),
    "simple": ("xyz", "pixels"),
    "unpaired": ("wrist", "video"),
    "detail": ("wrist_local", "video_local"),
}
SENSORS = (
    "video",
    "wrist",
    "xyz",
    "pixels",
    "video_key",
    "wrist_key",
    "video_local",
    "wrist_local",
)
# Values from the teaching movements have no role in the study scores.
FILES = ("check", "paired", "previous", "new", "turn", "check_movement")


def movement(split):
    table = rate.recordings(split)
    readings = {k: table[k, "arc"] for k in SENSORS}
    clip = detail.load(split)
    results = {k: np.repeat(v[None], len(rate.SEEDS), axis=0) for k, v in readings.items()}
    for source in ("video", "pixels", "wrist"):
        results[source + "_l1"] = np.repeat(clip[source, "L1"][None], len(rate.SEEDS), axis=0)
    for arm, streams in MAP.items():
        nets = [rate.load(arm, s) for s in rate.SEEDS]
        for sensor in streams:
            values = [rate.apply(net, readings[sensor]) for net in nets]
            results[arm + "_" + sensor] = np.stack(values)
    return results


def language(split):
    table = words.read(split)
    del table["labels"]
    results = {}
    for arm in lang.ARMS:
        x = lang.inputs(table, arm)
        rows = []
        for seed in rate.SEEDS:
            values = lang.scores(lang.load(arm, seed), x)
            if split == "check":
                with np.load(lang.ROOT / (lang.name(arm, seed) + ".npz"), allow_pickle=False) as f:
                    np.testing.assert_allclose(values, f["check"], atol=5e-4, rtol=2e-5)
            rows.append(values)
        results[arm] = np.stack(rows)
    return results


def answers(part):
    with np.load(ROOT / f"{part}.npz", allow_pickle=False) as f:
        packet = dict(f)
    if part in words.SPLITS:
        prompts, voices = words.words(part)
        want = (len(rate.SEEDS), 1 + len(voices), len(prompts), 7)
        keys = set(lang.ARMS)
    else:
        n, *_, codes = data.SPLITS[part.split("_")[0]]
        want = (len(rate.SEEDS), n, len(codes), data.STEPS)
        keys = (
            set(SENSORS)
            | {"pixels_l1", "video_l1", "wrist_l1"}
            | {a + "_" + k for a, s in MAP.items() for k in s}
        )
    p.check(set(packet) == keys, "Missing conditions")
    for x in packet.values():
        p.check(x.shape == want and np.isfinite(x).all(), "Invalid output")
        if part not in words.SPLITS:
            p.check(np.all(x >= 0), "Signed distance")
            np.testing.assert_allclose(x.sum(-1), 1.0, atol=1e-6, rtol=0)
    return packet


def generate(parts, write):
    torch.set_num_threads(1)
    lock.verify()
    for part in parts:
        file = ROOT / f"{part}.npz"
        if part in words.SPLITS:
            packet = language(part)
            eps = 5e-4
        else:
            packet = movement(part.split("_")[0])
            eps = 2e-5
        if write:
            ROOT.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as f:
                np.savez_compressed(f, **packet)
        for k, v in answers(part).items():
            np.testing.assert_allclose(v, packet[k], rtol=2e-5, atol=eps)
        print(part, len(packet), p.digest(file), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("parts", nargs="+", choices=FILES)
    q.add_argument("--write", action="store_true")
    generate(**vars(q.parse_args()))
