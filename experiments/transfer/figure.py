"""Vector rendering of the registered cameras and shapes, with an optional outcome table."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .design import BODIES, CAMERAS, planar
from .records import load_cases

ASSETS = Path("docs/assets")
COLORS = ("#FABC73", "#72DFCB", "#92B8FF", "#FB917D")
INK = "#EDF5F8"
MUTED = "#A7C0CF"
NAMES = ("Original T", "Mallet", "Elbow", "Step")
AXES = ("Original view", "Camera A", "Camera B")


def text(x, y, label, size=18, color=INK, bold=False, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}">{escape(label)}</text>'
    )


def rect(x, y, w, h, color, rad=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{color}"/>'


def svg(width, height, title, labels):
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img">',
        f"<title>{escape(title)}</title>",
        rect(0, 0, width, height, "#0D1E2A", 16),
        '<g font-family="Arial, Helvetica, sans-serif">',
        *labels,
        "</g>",
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def outline(body):
    """Perimeter of two joined bars, including protruding lower arms."""
    w = body.width / 2
    h = body.height
    a = body.offset - body.lower_width / 2
    b = body.offset + body.lower_width / 2
    y = h + body.lower_height
    return np.array([[-w, 0], [w, 0], [w, h], [b, h], [b, y], [a, y], [a, h], [-w, h]]) - body.com


def path(points, style):
    q = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polygon points="{q}" {style}/>'


def matrix():
    pair = load_cases()[0].astype(float)
    width = 1170
    lines = [
        text(36, 48, "One task, twelve views of the experiment", 30, INK, True),
        text(36, 79, "The same start and goal are valid for every outline and camera.", 20, MUTED),
    ]
    for x, label, color in [
        (732, "Block", COLORS[0]),
        (856, "Goal", COLORS[1]),
        (969, "Pusher", COLORS[2]),
    ]:
        lines.extend([rect(x, 36, 21, 12, color, 3), text(x + 30, 49, label, 19)])
    length = 220
    for col, label in enumerate(NAMES):
        lines.append(text(210 + col * 236 + length / 2, 129, label, 21, INK, True, "middle"))
    tile = np.array([[7.0, 7.0], [504.0, 7.0], [504.0, 504.0], [7.0, 504.0]])
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    circle = 15 * np.stack([np.cos(t), np.sin(t)], 1) + pair[0, :2]
    for i, camera in enumerate(CAMERAS.values()):
        top = 148 + 236 * i
        lines.append(text(34, top + 98, AXES[i], 21, INK, True))
        lines.append(text(34, top + 126, ["No tilt", "12° tilt", "−25° tilt"][i], 18, MUTED))
        lines.append(text(34, top + 151, ["No roll", "+10° roll", "−21° roll"][i], 18, MUTED))
        for j, body in enumerate(BODIES.values()):
            left = 210 + j * 236
            lines.append(rect(left, top, length, length, "#142C3D", 6))

            def draw(points, style, x=left, y=top, eye=camera):
                return path((eye.project(points) + 0.5) * (length / 512) + [x, y], style)

            lines.append(draw(tile, 'fill="#203E50" stroke="#7196A7" stroke-width="1.5"'))
            for k, style in [
                (1, 'fill="#234F56" stroke="#72DFCB" stroke-width="2" stroke-dasharray="4 2"'),
                (0, 'fill="#FABC73" stroke="#F9D497" stroke-width="1.2"'),
            ]:
                points = planar(outline(body), pair[k, 4]) + pair[k, 2:4]
                lines.append(draw(points, style))
            lines.append(draw(circle, 'fill="#92B8FF" stroke="#BDDAFF" stroke-width="1.1"'))
    lines.append(
        text(
            36,
            884,
            "Task 0  /  Projected geometry with the goal overlaid for comparison. The planner sees two separate RGB images.",
            18,
            MUTED,
        )
    )
    return svg(width, 910, "Controlled transfer on the first registered task", lines)


if __name__ == "__main__":
    (ASSETS / "transfer.svg").write_text(matrix(), encoding="utf-8")
