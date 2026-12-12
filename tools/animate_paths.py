"""Render the explanation from measured trajectories, using Pillow and FFmpeg.

Frames are simulated at 100 Hz. Playback is slowed down to show the first push.
Rendering uses no checkpoints and never invokes a planner.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

DATA = Path("benchmarks/illustration/motion.json")
BASE = "#0B1E2B"
PANEL = "#142F40"
PAPER = "#F0F8FC"
DIM = "#B4C9D6"
LINE = "#375462"
GOLD = "#FFD093"
MINT = "#75E9CE"
ROUTES = ("#75E9CE", "#A1C5FF", "#EBABFA")
W, H = 1440, 810
LENGTH = 16.8
RATIO = 2


def timing(t):
    """Chapter index and exact physics frame, including pauses."""
    if t < 6.0:
        return 0, min(140, max(0, round((t - 1.0) * 40)))
    if t < 12.4:
        return 1, min(140, max(0, round((t - 7.0) * 100 / 3)))
    return 2, 140


def rotation(a):
    return f"{abs(math.degrees(a)):.1f}° {'CW' if a >= 0 else 'CCW'}"


def position(pose):
    cx, cy, r = pose
    c, s = math.cos(r), math.sin(r)
    # Exact mass center of the two touching rectangles in simulator coordinates.
    points = [(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)]
    v = 285 / 7
    return [(cx + c * x - s * (y - v), cy + s * x + c * (y - v)) for x, y in points]


def dashed(start, end, on=7, off=5):
    x, y = start
    u, v = end[0] - x, end[1] - y
    length = math.hypot(u, v)
    if length < 1e-6:
        return
    a = 0
    while a < length:
        b = min(length, a + on)
        yield ((x + u * a / length, y + v * a / length), (x + u * b / length, y + v * b / length))
        a += on + off


def resource(fonts):
    if fonts is None:
        import matplotlib

        fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    return fonts


class Artist:
    def __init__(self, fonts):
        self.fonts = resource(fonts)
        self.data = json.loads(DATA.read_text())
        self.routes = self.data["trials"]
        self.times = []
        for row in self.routes:
            motion = row["frames"]
            self.times.append(
                next(i for i, f in enumerate(motion) if math.dist(f[4:6], motion[0][4:6]) > 0.001)
            )

    @lru_cache(maxsize=24)
    def font(self, size, bold):
        from PIL import ImageFont

        style = "-Bold" if bold else ""
        return ImageFont.truetype(str(self.fonts / f"DejaVuSans{style}.ttf"), size * RATIO)

    def text(self, x, y, word, size=24, color=PAPER, bold=False, anchor="lm", limit=None):
        font = self.font(size, bold)
        if limit is not None and font.getlength(word) > limit * RATIO:
            raise ValueError(
                f"Label too wide at {x},{y} ({font.getlength(word) / RATIO:.1f} > {limit}): {word}"
            )
        self.pen.text((x * RATIO, y * RATIO), word, fill=color, font=font, anchor=anchor)

    def box(self, x, y, w, h, fill, r=0):
        self.pen.rounded_rectangle(
            (x * RATIO, y * RATIO, (x + w) * RATIO, (y + h) * RATIO), radius=r * RATIO, fill=fill
        )

    @staticmethod
    def px(points):
        return [(round(x * RATIO), round(y * RATIO)) for x, y in points]

    def line(self, points, color, width=2):
        self.pen.line(self.px(points), fill=color, width=round(width * RATIO), joint="curve")

    def circle(self, p, r, color, edge=None, width=1):
        x, y = p
        self.pen.ellipse(
            ((x - r) * RATIO, (y - r) * RATIO, (x + r) * RATIO, (y + r) * RATIO),
            fill=color,
            outline=edge,
            width=round(width * RATIO),
        )

    def brand(self):
        for sign, color in zip([-1, 0, 1], ROUTES, strict=True):
            self.line(
                [(48 + k, 49 + sign * math.sin(math.pi * k / 60) * 14) for k in range(61)],
                color,
                2.5,
            )
        self.circle((48, 49), 4, PAPER)
        self.circle((108, 49), 5, BASE, PAPER, 2.5)
        self.text(127, 50, "Fiber-JEPA", 26, PAPER, True)
        self.text(1392, 50, "PUSH-T    /    SIMULATED EXAMPLE", 20, DIM, True, "rm")

    def chapter(self, stage):
        titles = [
            "Three paths share one predicted endpoint.",
            "Add the T. Replay the same commands.",
            "Which route turns the T clockwise?",
        ]
        copy = [
            "Fiber-JEPA calls this family of paths a fiber. Watch the pusher reach the ring.",
            "Each route touches the block at a different time and place.",
            "Fiber-JEPA predicts only the upper arc will do it. The simulation agrees.",
        ]
        self.text(46, 114, titles[stage], 44, PAPER, True, limit=1300)
        self.text(48, 172, copy[stage], 26, DIM, limit=1332)
        for i in range(3):
            self.box(310 + i * 55, 46, 43, 6, MINT if i == stage else LINE, 3)

    def panel(self, i, stage, k):
        row = self.routes[i]
        data = row["frames"]
        frame = data[k]
        offset = 0 if stage == 0 else 2
        x = 48 + i * 455
        color = ROUTES[i]
        if stage == 2 and row["forecast"][-1][-1] > 0:
            self.box(x - 3, 217, 440, 474, MINT, 21)
        self.box(x, 220, 434, 468, PANEL, 18)
        self.text(x + 22, 260, row["route"], 28, color, True)
        self.text(x + 410, 260, f"0{i + 1}", 20, DIM, True, "rm")
        self.line([(x + 22, 295), (x + 412, 295)], LINE, 1)
        for g in range(17):
            for v in range(11):
                self.circle((x + 25 + g * 24, 319 + v * 24), 1.2, "#305165")

        def view(p):
            return x + 217 + (p[0] - 234) * 1.10, 439 + (p[1] - 256) * 1.10

        if stage:
            initial = [view(q) for q in position(data[0][4:])]
            for a, b in zip(initial, initial[1:] + initial[:1], strict=True):
                for pair in dashed(a, b, on=6, off=4):
                    self.line(pair, "#7796A9", 1.7)
        pts = [view(f[offset : offset + 2]) for f in data]
        # The muted guide is the free-response path, even in the contact replay.
        guide = [view(data[0][:2])] + [view(q) for q in row["free"]]
        self.line(guide, "#496678", 2.4)
        self.line(pts[: k + 1], color, 4)
        self.circle(pts[0], 5, color)
        for j in range(10, k, 10):
            self.circle(pts[j], 3.5, color)
        goal = view(self.data["nominal_end"])
        self.circle(goal, 21, None, "#ADC7D8", 2.5)
        self.circle(pts[k], 16.5, color, "#E9F5FD", 2)
        if stage:
            shape = [view(q) for q in position(frame[4:])]
            self.pen.polygon(self.px(shape), fill=GOLD)
            self.line(shape + [shape[0]], "#FFE2BB", 1.8)
            self.circle(view(frame[4:6]), 3.5, "#955C29")
        self.line([(x + 22, 586), (x + 412, 586)], LINE, 1)
        mid = x + 217
        if stage == 2:
            self.text(x + 22, 617, "Predicted", 23, DIM)
            self.text(x + 412, 617, rotation(row["forecast"][-1][-1]), 23, PAPER, True, "rm")
            self.text(x + 22, 654, "Simulated", 23, DIM)
            self.text(x + 412, 654, rotation(frame[-1]), 23, GOLD, True, "rm")
        elif stage == 1:
            label = (
                "Before contact"
                if k < self.times[i]
                else f"First push at {self.times[i] * 0.01:.2f} s"
            )
            self.text(mid, 617, label, 22, DIM, False, "mm")
            distance = math.dist(frame[4:6], data[0][4:6])
            self.text(mid, 654, f"T moved {distance:.1f} px", 24, PAPER, True, "mm")
        else:
            length = sum(math.dist(a[:2], b[:2]) for a, b in zip(data, data[1:]))
            self.text(mid, 617, f"Path length  ·  {length:.0f} px", 22, DIM, False, "mm")
            label = (
                "Reached the ring"
                if k == 140
                else f"{math.dist(frame[:2], self.data['nominal_end']):.0f} px to the ring"
            )
            self.text(mid, 654, label, 24, color if k == 140 else PAPER, True, "mm")

    def frame(self, t):
        from PIL import Image, ImageDraw

        pic = Image.new("RGB", (W * RATIO, H * RATIO), BASE)
        self.pen = ImageDraw.Draw(pic)
        stage, k = timing(t)
        self.brand()
        self.chapter(stage)
        for i in range(3):
            self.panel(i, stage, k)
        if stage != 2:
            self.text(48, 742, "14 commands", 23, PAPER, True)
            self.text(1392, 742, f"{k / 100:.2f} s  /  1.40 s", 23, PAPER, True, "rm")
            self.box(271, 738, 866, 8, LINE, 4)
            if k:
                self.box(271, 738, 866 * k / 140, 8, MINT, 4)
        else:
            self.text(48, 742, "CW = clockwise     ·     CCW = counterclockwise", 23, DIM)
            self.text(1392, 742, "14 commands   /   seed 0", 22, PAPER, True, "rm")
        return pic


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fonts", type=Path, help="Directory containing DejaVuSans and DejaVuSans-Bold TTFs"
    )
    p.add_argument("--gif", type=Path, default=Path("docs/assets/fiber.gif"))
    p.add_argument("--mp4", type=Path, default=Path("reports/Fiber-JEPA-paths.mp4"))
    p.add_argument("--preview", type=Path, help="Only render chapter stills to this directory")
    a = p.parse_args()
    director = Artist(a.fonts)
    if a.preview:
        a.preview.mkdir(parents=True, exist_ok=True)
        for j, t in enumerate([0, 2.85, 5.0, 6.3, 9.9, 11.4, 14.8]):
            director.frame(t).resize((1152, 648), 3).save(a.preview / f"scene-{j}.png")
        return
    fps = 30
    a.gif.parent.mkdir(parents=True, exist_ok=True)
    a.mp4.parent.mkdir(parents=True, exist_ok=True)
    base = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "frames.mkv"
        encode = base + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "veryfast",
            str(source),
        ]
        with subprocess.Popen(encode, stdin=subprocess.PIPE) as proc:
            static = None
            for i in range(round(LENGTH * fps)):
                state = timing(i / fps)
                if static != state:
                    image = director.frame(i / fps).resize((1920, 1080), 3).tobytes()
                    static = state
                proc.stdin.write(image)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Failed to render frames")
        subprocess.run(
            base
            + [
                "-i",
                str(source),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-vf",
                "scale=out_color_matrix=bt709,format=yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-movflags",
                "+faststart",
                "-an",
                str(a.mp4),
            ],
            check=True,
        )
        palette = (
            "fps=15,scale=1152:648:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=192:stats_mode=full[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        )
        subprocess.run(
            base + ["-i", str(source), "-filter_complex", palette, "-loop", "0", str(a.gif)],
            check=True,
        )


if __name__ == "__main__":
    cli()
