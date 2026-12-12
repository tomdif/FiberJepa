"""Draw all fresh-panel rates and all twelve prospectively defined contrasts."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from experiments.replication.figure import ALIGNED, QUIET, RAW, circle, line
from experiments.transfer.figure import ASSETS, INK, MUTED, rect, svg, text
from experiments.transfer.records import read

from .design import ROOT

BLUE = "#94BAFF"
ORDER = (
    "legacy",
    "geometry",
    "pace",
    "frame",
    "fixed",
    "contour",
    "slow",
    "static",
    "chord",
    "smooth",
    "unmatched",
)


def rounded(x):
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def chart(summary):
    result = summary["fresh"]
    a = result["arms"]
    rows = [
        text(44, 53, "Getting into position by command 16", 34, INK, True),
        text(
            44,
            90,
            "60 new shape and camera pairs  ·  40 tasks each  ·  three fits  ·  25 commands including a ten-step hold",
            20,
            MUTED,
        ),
        line(44, 118, 1236, 118),
        text(44, 160, "Success on 7,200 attempts", 23, INK, True),
        text(582, 160, "Paired differences in percentage points", 23, INK, True),
        line(552, 142, 552, 747),
    ]

    def axis(pp):
        return 847 + pp * 4.5

    for i, m in enumerate(ORDER):
        y = 219 + 44 * i + (12 if i >= 6 else 0)
        p = a[m]["rate_pct"]
        col = ALIGNED if m == "contour" else RAW if m == "legacy" else BLUE
        rows.extend(
            [
                text(44, y + 6, m.title(), 19, INK, m == "contour"),
                rect(170, y - 9, 255, 18, QUIET, 3),
                rect(170, y - 9, 2.55 * p, 18, col, 3),
                text(515, y + 6, f"{rounded(p)}%", 19, col, m in ("legacy", "contour"), "end"),
            ]
        )
    for u in (0, 20, 40, 60):
        x = axis(u)
        rows.extend(
            [
                line(x, 205, x, 695, MUTED if u == 0 else QUIET),
                text(x, 193, str(u), 16, MUTED, anchor="middle"),
            ]
        )
    rows.append(text(1235, 193, "Change", 16, MUTED, anchor="end"))
    for i, item in enumerate(result["contrasts"]):
        y = 220 + 42 * i
        label = item["left"].title() + " − " + item["right"].title()
        lo, hi = item["interval_pp"]
        color = ALIGNED if lo > 0 else RAW
        value = item["points"]
        rows.extend(
            [
                text(582, y + 6, label, 18, INK, i == 0),
                line(axis(lo), y, axis(hi), y, color, 4),
                line(axis(lo), y - 6, axis(lo), y + 6, color, 2),
                line(axis(hi), y - 6, axis(hi), y + 6, color, 2),
                circle(axis(value), y, color, 5),
                text(1235, y + 6, f"{rounded(value):+.2f}", 19, color, True, "end"),
            ]
        )
    rows.extend(
        [
            line(44, 468, 520, 468),
            text(44, 729, "Each system sees the same start and goal images.", 17, MUTED),
            text(
                582, 729, "Gold intervals include zero. Their direction remains uncertain.", 17, RAW
            ),
            line(44, 757, 1236, 757),
            text(
                44,
                793,
                "Intervals use 50,000 resamples of whole pairs with 99.583% coverage per contrast after adjustment.",
                18,
                MUTED,
            ),
            text(
                44,
                825,
                "The complete controller improved on all 60 pairs. The embedding loss and temporal inverse remain unresolved.",
                18,
                INK,
                True,
            ),
        ]
    )
    return svg(1280, 858, "Contour 75.22% and Legacy 19.46% on 60 new shape and camera pairs", rows)


if __name__ == "__main__":
    (ASSETS / "contour.svg").write_text(chart(read(ROOT / "summary.json")))
