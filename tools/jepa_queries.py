"""Read the public search receipt, or repeat the *same* date partitions with gh.

New searches will differ as GitHub updates its index. This is read-only. No
checkout, third-party import, embedded link traversal or repository execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/survey"


def validate(data):
    union = set()
    forks = set(data["forks"])
    counts = {}
    for query, parts in data["queries"].items():
        if "is:public" not in query.split() or not re.fullmatch(r'[A-Za-z0-9_,:" ]+', query):
            raise ValueError("Expect a public GitHub metadata query")
        previous = date(2006, 12, 31)
        reported = received = 0
        ids = set()
        for part in parts:
            first, last, n, keys = part
            if date.fromisoformat(first) - previous != timedelta(days=1) or last < first:
                raise ValueError("Gap or overlapping dates in a search")
            previous = date.fromisoformat(last)
            if (
                n > 1000
                or keys != sorted(set(keys))
                or any(type(i) is not int or i < 1 for i in keys)
            ):
                raise ValueError("Invalid result page")
            reported += n
            received += len(keys)
            ids.update(keys)
        if previous.isoformat() != data["until"] or len(ids) != received:
            raise ValueError("Incomplete partition or duplicate ID across dates")
        union.update(ids)
        counts[query] = [reported, len(ids)]
    if not forks.issubset(union) or len(forks) != len(data["forks"]):
        raise ValueError("Unknown or duplicate fork")
    return dict(
        queries=len(counts),
        intervals=sum(map(len, data["queries"].values())),
        distinct=len(union),
        forks=len(forks),
        nonforks=len(union - forks),
        summed_row_gap=sum(r - u for r, u in counts.values()),
        mismatches={q: x for q, x in counts.items() if x[0] != x[1]},
    )


def page(query, first, last, p):
    time.sleep(3)
    raw = subprocess.check_output(
        [
            "gh",
            "api",
            "-X",
            "GET",
            "search/repositories",
            "-f",
            f"q={query} created:{first}..{last}",
            "-f",
            "sort=stars",
            "-F",
            "per_page=100",
            "-F",
            f"page={p}",
        ],
        timeout=100,
    )
    response = json.loads(raw)
    if response["incomplete_results"]:
        raise RuntimeError("Incomplete GitHub API response. Resume after a pause.")
    return response


def repeat(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    forks = {}
    queries = {}
    for j, (query, parts) in enumerate(data["queries"].items()):
        rows = []
        for first, last, _, _ in parts:
            path = cache / f"{j:03d}-{first}-{last}.json"
            if not path.exists():
                result = page(query, first, last, 1)
                n = result["total_count"]
                if n > 1000:
                    raise ValueError("Partition now exceeds 1,000. Narrow the dates.")
                items = list(result["items"])
                for i in range(2, (n + 99) // 100 + 1):
                    items.extend(page(query, first, last, i)["items"])
                flags = {
                    str(r["id"]): r["fork"]
                    for r in items
                    if not r["private"] and r["visibility"] == "public"
                }
                path.write_text(json.dumps([query, n, flags]))
            q, n, flags = json.loads(path.read_text())
            if query != q:
                raise ValueError("Use a separate directory for a different search")
            forks.update(flags)
            rows.append([first, last, n, sorted(map(int, flags))])
        queries[query] = rows
        print(j + 1, query, flush=True)
    return dict(
        until=data["until"], forks=sorted(int(i) for i, b in forks.items() if b), queries=queries
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "--repeat",
        type=Path,
        metavar="CACHE",
        help="Use the GitHub API. Local verification is the default.",
    )
    dest = a.parse_args().repeat
    baseline = json.loads((ROOT / "github.json").read_text())
    expected = json.loads((ROOT / "screen.json").read_text())
    if (
        validate(baseline) != expected["search"]
        or hashlib.sha256((ROOT / "github.json").read_bytes()).hexdigest()
        != expected["search_sha256"]
    ):
        raise ValueError("GitHub receipt changed")
    print("GitHub snapshot", expected["search"]["distinct"], "distinct repositories")
    if dest:
        current = repeat(baseline, dest)
        print("New search", validate(current))
        (dest / "github.json").write_text(json.dumps(current) + "\n")
