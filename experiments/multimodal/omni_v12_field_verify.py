"""Save validation images for cross-platform comparison of RGB rounding."""

import base64
import zlib
from pathlib import Path

import cv2
import numpy as np

from . import omni_v12_light_anchor as light
from . import omni_v12_light_field as field
from . import omni_v12_novel as src
from .omni_v12_cache import file_digest, save_json


def run():
    cv2.setNumThreads(1)
    dst = src.f.OUT.parent / "comparison/field_verify"
    dst.mkdir(parents=True, exist_ok=True)
    for t in src.f.TASKS:
        db = src.Unseen(t)
        cfg = dict(
            code=file_digest(Path(__file__)),
            registry=src.REGISTRY[t],
            loader=file_digest(Path(src.__file__)),
            light=file_digest(Path(light.__file__)),
            field=file_digest(Path(field.__file__)),
            numpy=str(np.__version__),
            cv=str(cv2.__version__),
        )
        rows = {}
        for i in range(32):
            for s in ("standard", "cross"):
                j, x, g = db.select(i, s)
                for name, policy in (("light_control", light), ("field_control", field)):
                    for mode in ("clean", "exposure", "shadow"):
                        raw = light.change(x[0], mode)
                        y, rec = policy.anchor(raw, g[0])
                        content = (
                            base64.b64encode(zlib.compress(y.tobytes(), 1)).decode("ascii")
                            if rec["used"]
                            else None
                        )
                        rows[f"{name}/{s}/{i}/{mode}"] = dict(
                            j=j,
                            raw=src.f.sha(raw),
                            goal=src.f.sha(g),
                            seen=src.f.sha(y),
                            record=rec,
                            content=content,
                        )
        dest = dst / (t + ".json")
        assert not dest.exists()
        save_json(dest, dict(cfg=cfg, rows=rows))
        print(t, len(rows), dest.stat().st_size)


if __name__ == "__main__":
    run()
