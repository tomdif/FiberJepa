"""Read frame-aligned R1Pro RGB-D from the public v3 demonstrations, in metres."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from .demos import EPISODES


def decode_depth(raw, info):
    if info["video.pix_fmt"] != "gray12le" or not info["video.use_log"]:
        raise ValueError("Expected logarithmic 12-bit data")
    shift = info["video.shift"]
    lo = np.log(info["video.depth_min"] + shift)
    hi = np.log(info["video.depth_max"] + shift)
    return (np.exp(lo + (hi - lo) * raw.astype(np.float64) / 4095.0) - shift).astype(np.float32)


class Samples:
    def __init__(self, root=Path("demos")):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.episodes = pq.read_table(self.root / EPISODES).to_pylist()
        self.streams = {}

    def read(self, episode, t, kind="rgb", sensor="zed"):
        e = self.episodes[int(episode)]
        if not (0 <= t < e["length"]):
            raise IndexError("Frame outside this episode")
        key = f"observation.{kind}.{sensor}_link_camera_0"
        prefix = f"videos/{key}/"
        name = self.info["video_path"].format(
            video_key=key,
            chunk_index=e[prefix + "chunk_index"],
            file_index=e[prefix + "file_index"],
        )
        path = self.root / name
        if path not in self.streams:
            while len(self.streams) >= 4:
                self.streams.pop(next(iter(self.streams))).close()
            self.streams[path] = av.open(str(path))
            self.streams[path].streams.video[0].thread_count = 3
        video = self.streams[path]
        stream = video.streams.video[0]
        index = round(e[prefix + "from_timestamp"] * 30) + int(t)
        pts = round(index / 30 / stream.time_base)
        video.seek(pts, stream=stream)
        frame = next(f for f in video.decode(stream) if f.pts >= pts)
        if frame.pts != pts:
            raise ValueError("Video does not contain the requested frame")
        if kind == "rgb":
            return frame.to_ndarray(format="rgb24")
        raw = frame.to_ndarray(format="gray12le")
        return decode_depth(raw, self.info["features"][key]["info"])

    def rgbd(self, episode, t, sensor="zed"):
        return (self.read(episode, t, "rgb", sensor), self.read(episode, t, "depth_linear", sensor))

    def close(self):
        for reader in self.streams.values():
            reader.close()
        self.streams = {}
