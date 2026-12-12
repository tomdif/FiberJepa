"""Figure from the original transfer study. No simulator or graphics dependencies."""

from .figure import ASSETS, INK, MUTED, rect, svg, text
from .records import BASE, read


def chart(report):
    panels = report["panels"]
    colors = ["#72DFCB", "#92B8FF", "#FABC73", "#D9C1FF"]
    names = ["Fiber", "Chord", "Smooth", "Static"]
    lefts = [275, 484, 693, 902]
    lines = [
        text(36, 48, "Can the pusher reach the block’s goal and hold it?", 31, INK, True),
        text(
            36,
            82,
            "Success within 25 commands   /   240 common starts   /   3 trained models   /   10-step hold",
            20,
            MUTED,
        ),
        rect(21, 449, 1086, 87, "#153644", 10),
    ]
    for x, m, c in zip(lefts, names, colors):
        lines.append(text(x, 133, m, 22, c, True))
    for i, (key, label) in enumerate(
        zip(
            ("original", "outline", "camera", "joint"),
            ("Original T and view", "New shape", "New view", "Both changed"),
        )
    ):
        y = 153 + 100 * i
        group = panels[key]["arms"]
        count = group["fiber"]["n"]
        lines.extend(
            [
                text(36, y + 33, label, 21, INK, True),
                text(36, y + 62, f"{count:,} per planner", 18, MUTED),
            ]
        )
        for x, m, c in zip(lefts, names, colors):
            item = group[m.lower()]
            rate = item["rate_pct"]
            lines += [
                text(x, y + 33, f"{rate:.2f}%", 23, c, True),
                text(x + 174, y + 32, f"{item['solved']} held", 16, MUTED, anchor="end"),
                rect(x, y + 49, 174, 10, "#304A58", 3),
                rect(x, y + 49, 174 * rate / 60, 10, c, 2),
            ]
    lines.append(
        text(
            36,
            580,
            "All bars run from 0 to 60%. Only the final row is the primary test. Each start contributes to every row.",
            18,
            MUTED,
        )
    )
    return svg(1128, 612, "Success drops sharply after moving the camera", lines)


if __name__ == "__main__":
    (ASSETS / "transfer-results.svg").write_text(
        chart(read(BASE / "summary.json")), encoding="utf-8"
    )
