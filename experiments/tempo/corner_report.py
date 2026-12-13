"""Regrade both corner panels, the diagnostic releases and the matched controls."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body
from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require, sha

from .corner_panel import ARMS, DRAWS, FOLDER, PAIRS, PRIMARY, SEED, TRACES, verify
from .corner_set import CAPS, END, GROUPS, clearance, suite
from .corner_trial import PILOTS, RULES
from .pace_report import altered
from .statistics import grade

HEADER = (
    "fit",
    "policy",
    "pair",
    "start",
    "entry",
    "hold",
    "clear",
    "override_count",
    "first_override",
    "different_at",
)
PROBES = ("slide", "wedge")


def first(flags):
    return np.where(flags.any(1), flags.argmax(1) + 1, -1)


def hits(h, t):
    return (h > 0) & (h <= t)


def verify_npz(path, ledger, seen):
    name = str(Path("results") / Path(*path.parts[-3:]))
    if path.stem in PROBES:
        name = str(Path("results") / Path(*path.parts[-2:]))
    require(name not in seen and sha(path) == ledger[name]["sha256"], "Trace identity " + name)
    seen.add(name)
    with np.load(path, allow_pickle=False) as z:
        raw = dict(z)
    require(all(np.isfinite(v).all() for v in raw.values()), "Nonfinite arrays")
    return raw


def probes(folder, ledger, seen):
    """Recompute the distances on two privileged physics studies."""
    from . import slide_test as slide
    from . import wedge_test as wedge

    folder = folder / PILOTS.name
    s = verify_npz(folder / "slide.npz", ledger, seen)
    require(
        all(
            np.array_equal(s[key], vals)
            for key, vals in [
                ("rates", slide.RATES),
                ("taps", slide.TAPS),
                ("depths", slide.DEPTHS),
            ]
        ),
        "Slide conditions",
    )
    require(s["pose"].shape == (GROUPS, 17280, slide.LENGTH, 3), "Slide count")
    for j, spec in enumerate(suite()[0]):
        body, _, _, idx, margin = slide.samples(Body(**spec["body"]))
        delta = slide.displacement(s["pose"][j], body, idx) - margin[:, None]
        # Independent CPU recomputation may differ in the last few bits
        # of a sampled gap. The stored file and simulator replay stay exact.
        require(np.allclose(delta, s["gain"][j], rtol=0, atol=1e-12), "Slide travel")
    gain = s["gain"].reshape(
        GROUPS, 2, 48, len(slide.DEPTHS), len(slide.TAPS), len(slide.RATES), slide.LENGTH
    )
    peak = gain.max(-1).mean((0, 2))
    w = verify_npz(folder / "wedge.npz", ledger, seen)
    require(
        w["pose"].shape == (GROUPS, int(np.prod(wedge.LAYOUT)), wedge.DURATION, 3), "Wedge count"
    )
    travel = wedge.margins(w["pose"])
    release = (travel.reshape(GROUPS, *wedge.LAYOUT, wedge.DURATION).max(-1) >= 30).sum((0, 1, 2))
    return dict(
        slide=dict(
            probes=int(np.prod(s["pose"].shape[:2])),
            axes=["face", "inward", "contact_fraction", "speed"],
            inward=slide.DEPTHS,
            contact_fraction=slide.TAPS,
            speed=slide.RATES,
            mean_peak_gain=peak.round(7).tolist(),
        ),
        wedge=dict(
            probes=int(np.prod(w["pose"].shape[:2])),
            axes=["gap", "pressure", "speed"],
            gap=wedge.GAPS.tolist(),
            pressure=wedge.PRESS,
            speed=wedge.DRIVE,
            starts=GROUPS * 2 * wedge.COUNT,
            released=release.tolist(),
        ),
    )


def tags(pilot):
    return ("renew", *[k for k in RULES if k != "renew"]) if pilot else ARMS


def fits(pilot):
    return (0,) if pilot else SEEDS


def groups(pilot):
    return GROUPS if pilot else PAIRS


def collect(root, pilot):
    ledger = read(
        FOLDER.parents[1] / "artifacts" / ("tempo-pin.json" if pilot else "tempo-corners.json")
    )["files"]
    seen = set()
    settings, cases = suite() if pilot else verify()
    parent = root / (PILOTS.name if pilot else TRACES.name)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    for fit in fits(pilot):
        for j, (spec, tasks) in enumerate(zip(settings, cases, strict=True)):
            body = Body(**spec["body"])
            for tag in tags(pilot):
                file = parent / f"{tag}_s{fit}" / f"trial{j:02d}.npz"
                data = verify_npz(file, ledger, seen)
                u = data["actions"]
                require(u.shape == (COUNT, END, 2) and np.abs(u).max() <= 1, "Action bounds")
                require(data["pose"].shape == (COUNT, END, 3), "Pose record")
                a, h = grade(tasks, body, data["pose"])
                require(
                    np.array_equal(a, data["first"]) and np.array_equal(h, data["hold"]), "Regrade"
                )
                c = first(clearance(body, data["pose"]) >= 30.0)
                use = data["override"]
                require(
                    use.shape == (COUNT, END)
                    and use.dtype == bool
                    and not np.any(use & data["brake"]),
                    "Override flags",
                )
                begin = first(use)
                if tag == "renew":
                    baseline = data
                for key in ("goal", "matrix", "estimated", "geometry"):
                    require(np.array_equal(data[key], baseline[key]), "Different input " + key)
                diff = altered(baseline["actions"], u)
                prefix = RULES[tag][0]
                require(
                    not use[:, :prefix].any()
                    and np.array_equal(baseline["actions"][:, :prefix], u[:, :prefix]),
                    "Different prefix",
                )
                require(
                    ((diff < 0) | ((begin > 0) & (diff >= begin))).all(), "Difference before use"
                )
                if tag == "renew":
                    require(not use.any(), "Renew override")
                for i in range(COUNT):
                    writer.writerow(
                        [fit, tag, j, i, a[i], h[i], c[i], use[i].sum(), begin[i], diff[i]]
                    )
    extra = probes(root, ledger, seen) if pilot else None
    require(seen == set(ledger), "Missing or extra archives")
    return buf.getvalue(), extra


def parse(table, pilot):
    records = csv.reader(io.StringIO(table))
    require(tuple(next(records)) == HEADER, "Headers")
    names = tags(pilot)
    out = {name: np.empty((groups(pilot), len(fits(pilot)), COUNT, 6), int) for name in names}
    for m, fit in enumerate(fits(pilot)):
        for j in range(groups(pilot)):
            for tag in names:
                for i in range(COUNT):
                    row = next(records)
                    require(row[:4] == [str(fit), tag, str(j), str(i)], "Task order")
                    a, h, c, n, o, d = map(int, row[4:])
                    require(a == -1 or 1 <= a <= END, "Entry")
                    require(h == -1 or (a > 0 and a + 9 <= h <= END), "Hold")
                    require(c == -1 or 1 <= c <= END, "Clear")
                    require(
                        (o == -1 and n == 0) or RULES[tag][0] < o <= END and 0 < n <= END - o + 1,
                        "Override",
                    )
                    require(d == -1 or (o > 0 and o <= d <= END), "Prefix")
                    out[tag][j, m, i] = a, h, c, n, o, d
    require(next(records, None) is None, "Unexpected rows")
    return out


def comparison(new, old, bootstrap=False):
    a = hits(new, END)
    b = hits(old, END)
    z = a.astype(float) - b
    out = dict(
        won=int((z > 0).sum()),
        lost=int((z < 0).sum()),
        both=int((a & b).sum()),
        neither=int((~(a | b)).sum()),
        change_pp=round(float(z.mean() * 100), 6),
    )
    if bootstrap:
        rng = np.random.Generator(np.random.PCG64(SEED))
        x = z.reshape(len(z), -1).mean(1) * 100
        idx = rng.integers(len(x), size=(DRAWS, len(x)))
        out.update(
            ci95_pp=np.quantile(x[idx].mean(1), [0.025, 0.975]).round(6).tolist(),
            improved_pairs=int((x > 0).sum()),
            worse_pairs=int((x < 0).sum()),
            paired_groups=len(x),
            resamples=DRAWS,
            seed=SEED,
        )
    return out


def summarize(table, pilot):
    parsed = parse(table, pilot)
    report = {}
    for name, vals in parsed.items():
        a, h, c, n, o, d = np.moveaxis(vals, -1, 0)
        report[name] = dict(
            starts=h.size,
            held={str(t): int(hits(h, t).sum()) for t in CAPS},
            entered_by_16=int(hits(a, 16).sum()),
            clear={str(t): int(hits(c, t).sum()) for t in (16, 25, 40, 60, 80)},
            reached_but_missed=int(((a > 0) & (h < 0)).sum()),
            active=int((n > 0).sum()),
            overrides=int(n.sum()),
            changed=int((d > 0).sum()),
            mean_commands_miss_81=round(float(np.where(h < 0, END + 1, h).mean()), 6),
            by_fit=(h > 0).sum((0, 2)).tolist(),
            by_pair=(h > 0).sum((1, 2)).tolist(),
            vs_ratchet=comparison(h, parsed["ratchet"][..., 1]),
            vs_early=comparison(h, parsed["early"][..., 1]),
        )
    result = dict(
        settings=groups(pilot),
        fits=fits(pilot),
        trials=sum(x["starts"] for x in report.values()),
        results=report,
    )
    if not pilot:
        result["primary"] = comparison(*(parsed[k][..., 1] for k in PRIMARY), bootstrap=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    prefix = "development" if args.pilot else "test"
    files = {}
    if args.out:
        require(args.root and not args.out.exists(), "Use --root and a new export directory")
        args.out.mkdir(parents=True)
    if args.root:
        table, extra = collect(args.root, args.pilot)
        if extra is not None:
            files["probes.json"] = json.dumps(extra, indent=2, allow_nan=False) + "\n"
    else:
        if not args.pilot:
            verify()
        table = (FOLDER / (prefix + ".csv")).read_text()
    result = summarize(table, args.pilot)
    files[prefix + ".csv"] = table
    files[prefix + ".json"] = json.dumps(result, indent=2, allow_nan=False) + "\n"
    for key, value in files.items():
        if args.out:
            (args.out / key).write_text(value)
        else:
            require((FOLDER / key).read_text() == value, key)
    print("corner attempts", result["trials"], "primary", result.get("primary"))


if __name__ == "__main__":
    main()
