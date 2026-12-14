"""Bundle the measured trajectories and synchronized videos as one offline HTML replay."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

from . import film
from . import protocol as p

NAME = "Fiber-JEPA-cubes"
OUT = Path("output/visualizations") / (NAME + ".html")
WIDTH = 800
HEIGHT = 600


def read(arm):
    v = json.loads((film.DIR / (arm + ".json")).read_text())
    p.check(
        v["name"] == arm
        and v["fps"] == film.FPS
        and v["width"] == film.WIDTH
        and v["height"] == film.HEIGHT
        and len(v["trace"]) == v["length"] + 1,
        "Wrong ledger",
    )
    p.check(
        v["missed"] == [i for i, r in enumerate(v["trace"]) if i and r[5] != v["trace"][i - 1][5]],
        "Bad trigger list",
    )
    p.check(
        all(
            0 <= r[0] <= 16 and 0 <= r[1] < len(film.trial.STAGES) and len(r) == 10
            for r in v["trace"]
        ),
        "Malformed timeline",
    )
    return v


def stitch(dest, records):
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    filters = []
    longest = max(r["length"] for r in records)
    for i, r in enumerate(records):
        args += ["-i", str(film.DIR / (r["name"] + ".mp4"))]
        filters.append(
            f"[{i}:v]scale={WIDTH}:{HEIGHT}:flags=lanczos,tpad=stop_mode=clone:stop={longest - r['length']}[a{i}]"
        )
    filters.append("[a0][a1]hstack=inputs=2:shortest=1[stack]")
    args += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[stack]",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        "-movflags",
        "+faststart",
        "-crf",
        "20",
        "-g",
        str(film.FPS),
        "-preset",
        "fast",
        str(dest),
    ]
    subprocess.run(args, check=True)


def build(reuse):
    records = [read(m) for m in film.ARMS]
    a, b = records
    p.check(
        a["start"] == b["start"]
        and (a["length"], b["length"]) == (1465, 3000)
        and (len(a["missed"]), len(b["missed"])) == (0, 17)
        and a["solved"]
        and not b["solved"]
        and b["missed"][0] == 1472,
        "Unexpected selection",
    )
    f = film.DIR / "both.mp4"
    if not reuse:
        stitch(f, records)
    desc = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate",
                "-of",
                "json",
                str(f),
            ],
            text=True,
        )
    )["streams"][0]
    p.check(
        desc["width"] == 2 * WIDTH
        and desc["height"] == HEIGHT
        and int(desc["nb_frames"]) == b["length"] + 1
        and desc["avg_frame_rate"] == f"{film.FPS}/1",
        "Incorrect media length",
    )
    source = Path(__file__).with_name("replay.html").read_text()
    for label, replacement in (
        (
            "__LEDGERS__",
            json.dumps(records, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
        ),
        ("__FILM__", base64.b64encode(f.read_bytes()).decode("ascii")),
    ):
        p.check(source.count(label) == 1, "Template drift")
        source = source.replace(label, replacement)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(source)
    print(OUT, OUT.stat().st_size, p.digest(OUT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Use the previously combined video")
    build(parser.parse_args().reuse)
