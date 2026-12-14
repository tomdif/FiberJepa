"""Diagnostic only. Apply the eight-cube optical filter to the original 16-cube miss."""

from unittest.mock import patch

import cv2
import numpy as np

from . import protocol as p
from . import seam_pilot, visual
from . import visual_study as src

EXPECTED = "90b54ce8f61b6707766cff07f4d193e3ca2429f416bbf95c84eae8819fde29a4"


def run():
    cv2.setNumThreads(1)
    src.verify()
    key = "two", 16, 42, 2
    i = 4
    base = src.unpack(src.read(key))[i]
    p.check(not base["solved"] and base["length"] == 3000 and base["misses"] == 39, "Wrong trial")
    env, cam = src.fixture(16)
    try:
        with patch.object(visual, "Visual", seam_pilot.Filter):
            d = src.episode(env, cam, *key, i)
        for k in ("seed", "initial", "goal", "target_rgb"):
            np.testing.assert_array_equal(d[k], base[k])
        np.testing.assert_array_equal(d["rgb"][0], base["rgb"][0])
        for k, v in src.episode(env, cam, *key, i, d).items():
            np.testing.assert_array_equal(v, d[k], err_msg=k)
        src.reconstruct(16, d)
        p.check(
            p.key(d["actions"]) == EXPECTED
            and d["solved"]
            and d["length"] == 1378
            and not d["misses"],
            "Unexpected trace",
        )
        print("Diagnostic", d["length"], d["misses"], p.key(d["actions"]))
    finally:
        cam.close()
        env.close()


if __name__ == "__main__":
    run()
