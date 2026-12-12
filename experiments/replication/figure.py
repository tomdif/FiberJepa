"""Plot the paired observations and all seven registered intervals."""

from __future__ import annotations

from experiments.transfer.figure import ASSETS, INK, MUTED, svg, text
from experiments.transfer.records import read

from .design import ROOT

RAW = "#FABC73"
ALIGNED = "#72DFCB"
QUIET = "#294253"


def line(x, y, x2, y2, color=QUIET, weight=1):
    return f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{weight}" />'


def circle(x, y, color, r=4.8):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" />'


def chart(report):
    a = report["arms"]
    pairs = list(zip(a["raw"]["fiber"]["by_pair"], a["rectified"]["fiber"]["by_pair"]))
    pairs.sort(key=lambda p: (p[1], p[0]))
    count = a["raw"]["fiber"]["n"] / len(pairs)
    rows = [
        text(42, 54, "What changed when Fiber could locate the board?", 32, INK, True),
        text(
            42,
            91,
            "Each line joins two grades for the same shape, view, 40 starts and three trained models.",
            21,
            MUTED,
        ),
        circle(70, 136, RAW, 7),
        text(90, 143, f"Raw images   {a['raw']['fiber']['rate_pct']:.2f}%", 22, RAW, True),
        circle(389, 136, ALIGNED, 7),
        text(
            409,
            143,
            f"Aligned images   {a['rectified']['fiber']['rate_pct']:.2f}%",
            22,
            ALIGNED,
            True,
        ),
        text(1125, 143, "60 shape and camera pairs", 20, MUTED, anchor="end"),
    ]

    def y(value):
        return 404 - value * 5.1

    for tick in range(0, 41, 10):
        rows.extend(
            [
                line(97, y(tick), 1134, y(tick)),
                text(75, y(tick) + 6, f"{tick}%", 18, MUTED, anchor="end"),
            ]
        )
    for i, (r, s) in enumerate(pairs):
        x = 106 + 17.25 * i
        y0, y1 = y(100 * r / count), y(100 * s / count)
        rows.extend(
            [line(x, y0, x, y1, "#517482", 2.5), circle(x, y0, RAW), circle(x, y1, ALIGNED)]
        )
    rows.extend(
        [
            text(96, 448, "Lowest aligned success", 18, MUTED),
            text(1133, 448, "Highest aligned success", 18, MUTED, anchor="end"),
            line(40, 479, 1135, 479),
            text(42, 529, "Paired differences in success", 28, INK, True),
            text(
                42,
                565,
                "Points to the right favor Fiber or alignment. Intervals adjust for seven comparisons.",
                20,
                MUTED,
            ),
            text(1128, 618, "Change in percentage points", 18, MUTED, anchor="end"),
        ]
    )

    def xvalue(num):
        return 420 + 17 * num

    for tick in (0, 5, 10, 15, 20):
        x = xvalue(tick)
        rows.extend(
            [
                line(x, 636, x, 966, MUTED if tick == 0 else QUIET),
                text(x, 618, str(tick), 18, MUTED, anchor="middle"),
            ]
        )
    for i, item in enumerate(report["contrasts"]):
        a, b = item["left"].split("_"), item["right"].split("_")
        name = ("Raw" if i < 3 else "Aligned") + f"    Fiber − {b[1].title()}"
        color = RAW if a[0] == "raw" else ALIGNED
        if a[0] != b[0]:
            name = "Fiber    Aligned − raw"
            color = INK
        low, high = item["interval_pp"]
        value = item["points"]
        y0 = 659 + 47 * i
        rows.extend(
            [
                text(44, y0 + 7, name, 20, color, i == 6),
                line(xvalue(low), y0, xvalue(high), y0, color, 3),
                line(xvalue(low), y0 - 6, xvalue(low), y0 + 6, color, 2),
                line(xvalue(high), y0 - 6, xvalue(high), y0 + 6, color, 2),
                circle(xvalue(value), y0, color, 6),
                text(
                    1127,
                    y0 + 7,
                    f"{value:+.2f}    [{low:+.2f}, {high:+.2f}]",
                    20,
                    color,
                    i == 6,
                    "end",
                ),
            ]
        )
    rows.extend(
        [
            text(
                42,
                1016,
                "Each point estimate uses 7,200 paired attempts. The bootstrap resamples 60 whole pairs.",
                19,
                MUTED,
            )
        ]
    )
    return svg(
        1175, 1050, "Fiber improved after image alignment on all 60 shape and camera pairs", rows
    )


if __name__ == "__main__":
    (ASSETS / "replication.svg").write_text(chart(read(ROOT / "summary.json")), encoding="utf-8")
