"""Draw a forward pass from the released seed-0 model as a dependency-free SVG."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from examples.pusht_pro import scene
from fiber.pro.model import initial, load
from fiber.pro.optics import Moments
from fiberjepa import Fiber
from fiberjepa.inference import PRO_DIGESTS, checkpoint_digest

WIDTH, HEIGHT = 1320, 478
COLORS = ["#72DFCB", "#FABC73", "#92B8FF"]
INK = "#EDF5F8"
DIM = "#A2BAC9"


def label(x: int, y: int, words: str, *, size: int = 20, fill: str = INK, weight: int = 500) -> str:
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}">{words}</text>'


def shape(x: float, y: float, degrees: float, color: str, start: bool = False) -> str:
    ink = (
        'fill="none" stroke="#92AAB9" stroke-width=".9" stroke-dasharray="2.3 1.9"'
        if start
        else (f'fill="{color}" fill-opacity=".23" stroke="{color}" stroke-width="1.1"')
    )
    return (
        f'<path transform="translate({x:.2f},{y:.2f}) rotate({degrees:.2f})" {ink} '
        'd="M-26.25 -17.81H26.25V-4.69H6.56V34.68H-6.56V-4.69H-26.25Z"/>'
    )


@torch.no_grad()
def prediction(checkpoint: Path):
    if checkpoint_digest(checkpoint) != PRO_DIGESTS[0]:
        raise ValueError("The figure uses the frozen seed-0 checkpoint.")
    model = load(checkpoint, "cpu")
    measurement = Moments("cpu", trim=42)
    start = initial(measurement(torch.tensor(scene((104, 112), (42, 112)))[None]))
    h = 14
    response = Fiber(model.kernel[:3].numpy(), h)
    guesses = torch.zeros(3, h, 2)
    guesses[:, :, 1] = torch.tensor([[-0.48], [0.0], [0.48]]) * torch.cos(
        torch.linspace(0, math.pi, h)
    )
    actions = response.project(guesses, torch.tensor([92.0, 0.0]))
    paths = start[:, :2] + response.path(torch.zeros(3, 2, 2), actions)
    torch.testing.assert_close(paths[:, -1], torch.tensor([[134.0, 112.0]]).expand(3, -1))
    assert actions.abs().max() <= 1
    predictions = model.rollout(start.expand(3, -1), actions)

    return start, actions, paths, predictions


def render(checkpoint: Path) -> str:
    start, _, paths, predictions = prediction(checkpoint)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
        '<title id="title">One endpoint, three predicted outcomes</title>',
        '<desc id="desc">Three paths take the pusher from the same start to the same free-response endpoint. The learned contact model predicts three different final T poses.</desc>',
        '<defs><pattern id="grid" width="19" height="19" patternUnits="userSpaceOnUse"><circle cx="9" cy="9" r="1.1" fill="#2B4453"/></pattern></defs>',
        '<rect width="100%" height="100%" fill="#0D202D" rx="20"/>',
        '<g font-family="Inter, Helvetica Neue, Arial, sans-serif">',
        label(38, 53, "One endpoint, three predicted outcomes", size=34, weight=650),
        label(1010, 50, "FIBER-JEPA    /    14 STEPS", fill=DIM, size=19, weight=600),
        '<path d="M38 81H1282 M442 105V389 M878 105V389 M38 413H1282" stroke="#345061"/>',
    ]
    for i, (name, color) in enumerate(
        zip(("Upper arc", "Straight", "Lower arc"), COLORS, strict=True)
    ):
        origin = 436 * i
        pose = predictions[i, -1, 2:6]
        turn = math.degrees(math.atan2(float(pose[3]), float(pose[2])))
        move = float((pose[:2] - start[0, 2:4]).norm())
        points = [start[0, :2], *paths[i]]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        svg.extend(
            [
                label(origin + 40, 126, name, size=23, fill=color, weight=600),
                f'<rect x="{origin + 27}" y="147" width="386" height="201" fill="url(#grid)"/>',
                f'<g transform="translate({origin + 14},21) scale(2)">',
                shape(float(start[0, 2]), float(start[0, 3]), 0, DIM, start=True),
                shape(float(pose[0]), float(pose[1]), turn, color),
                f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.4" stroke-linejoin="round"/>',
                *[
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.45" fill="{color}"/>'
                    for x, y in points[1:-1]
                ],
                f'<circle cx="42" cy="112" r="4" fill="{color}"/>',
                f'<circle cx="134" cy="112" r="5" stroke="{color}" stroke-width="1.6" fill="#0D202D"/>',
                "</g>",
                label(
                    origin + 40,
                    383,
                    f"{move:.1f} px travel     /     {turn:+.1f}° rotation",
                    size=21,
                ),
            ]
        )
    svg.extend(
        [
            '<path d="M40 445H77" stroke="#92AAB9" stroke-dasharray="5 4" stroke-width="2"/>',
            label(91, 451, "Initial T", size=19, fill=DIM),
            '<rect x="226" y="437" width="23" height="15" fill="#467C7A" stroke="#72DFCB"/>',
            label(264, 451, "Predicted T", size=19, fill=DIM),
            '<path d="M461 445H511" stroke="#EDF5F8" stroke-width="2"/>',
            '<circle cx="461" cy="445" r="5" fill="#EDF5F8"/><circle cx="511" cy="445" r="6" fill="#0D202D" stroke="#EDF5F8" stroke-width="2"/>',
            label(530, 451, "Free-response pusher path", size=19, fill=DIM),
            label(1007, 451, "Synthetic RGB   ·   Seed 0", size=19, fill=DIM),
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    Path("docs/assets/paths.svg").write_text(render(Path("models/pro_0.pt")), encoding="utf-8")
