"""Rebuild or query the public JEPA paper and repository index. Stdlib only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/survey"
SNAPSHOT = "arxiv-metadata-oai-snapshot.json"
# Search the full stream, including hyphenless acronyms and plurals. Keep the
# complete recall-oriented sample so the boundaries of a claim remain visible.
FAMILY = re.compile(
    r"jepa|leworldmodel|\ble[- ]?wm\b|\blewam\b|joint[\W_]+embeddings?[\W_]+predict(?:ive|ion)",
    re.I,
)
TOPICS = {
    "planning": r"replan\w*|planning|planner\w*|trajectory optimization|predictive control|mpc|cem",
    "robot": r"robot\w*|embodied|visuomotor|manipulation|locomotion|grasping|droid|libero|push[- ]?t",
    "physical": r"physical|physics|friction|rigid[- ]body|contact|compliance|collision\w*|mechanics",
    "sensing": r"touch|tactile|wrench\w*|force[- ]torque|propriocep\w*|haptic\w*|shear",
    "memory": r"memory|in[- ]context|test[- ]time|online adaptation|history|system identification",
    "subgoals": r"sub[- ]?goals?|hierarch\w*|waypoints?|long[- ]horizon|multi[- ]scale",
    "decision": r"rank\w*|regret|choic\w*|selection|decision\w*|counterfactual\w*|misalign\w*",
    "uncertainty": r"uncertain\w*|probabilis\w*|risk|stochastic\w*|ensembles?|reliability|ambiguity",
    "geometry": r"3d|geometry|geometric|point clouds?|object[- ]centric|spatial",
    "action": r"actuation|actions?|controllab\w*|inverse dynamics|polic(?:y|ies)|actuators?",
    "driving": r"driving|vehicle\w*|traffic|navsim|nuscenes",
    "video": r"video\w*|temporal|spatiotemporal|motion",
    "language": r"language|text|linguistic|llms?|reasoning",
    "audio": r"audio|sounds?|music|speech|acoustic\w*",
    "science": r"molecul\w*|protein\w*|climate|weather|scientific|medical|patient\w*|brain|neural signals",
    "learning": r"collapse|variance|regulariz\w*|regularis\w*|optimization|theor\w*|convergence|gaussian",
}
PATTERNS = {k: re.compile(r"\b(?:" + p + r")\b", re.I) for k, p in TOPICS.items()}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plain(t):
    return " ".join((t or "").split())


def categories(text):
    return [name for name, pattern in PATTERNS.items() if pattern.search(text)]


def match_location(entry):
    title = plain(entry["title"])
    description = plain(entry["abstract"])
    return (
        "title" if FAMILY.search(title) else "abstract" if FAMILY.search(description) else "linked"
    )


def paper(entry, source):
    versions = entry["versions"]
    date = parsedate_to_datetime(versions[0]["created"]).astimezone(timezone.utc).date().isoformat()
    title = plain(entry["title"])
    return dict(
        id=entry["id"],
        version=versions[-1]["version"],
        date=date,
        title=title,
        field=entry["categories"].split()[0],
        match=match_location(entry),
        sources=source,
        topics=categories(title + " " + plain(entry["abstract"])),
    )


def encoded(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def scan(archive, links, private=None):
    """Run on the ZIP directly. Load a row at a time without extracting files."""
    known = {}
    for s, items in links.items():
        for i in items:
            known.setdefault(i, []).append(s)
    results = []
    with zipfile.ZipFile(archive) as z, z.open(SNAPSHOT) as stream:
        for n, line in enumerate(stream, 1):
            entry = json.loads(line)
            if entry["id"] not in known and match_location(entry) == "linked":
                continue
            row = paper(entry, known.pop(entry["id"], []))
            results.append(row)
            if private is not None:
                private.write(json.dumps(entry) + "\n")
    return n, sorted(results, key=lambda r: (r["date"], r["id"]), reverse=True), sorted(known)


def inspect(rows):
    return dict(
        total=len(rows),
        match=dict(Counter(r["match"] for r in rows)),
        topics=dict(Counter(t for r in rows for t in r["topics"])),
        sources=dict(Counter(s for r in rows for s in r["sources"])),
        earliest=rows[-1]["date"],
        latest=rows[0]["date"],
    )


def books(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(archive=None):
    snapshot = books(ROOT / "snapshot.json")
    citations = books(ROOT / "links.json")
    source = ROOT / "papers.jsonl"
    if snapshot["sha256"] != digest(source):
        raise ValueError("Paper export changed")
    papers = lines(source)
    unique = {}
    for p in papers:
        i = p["id"]
        if i in unique or not re.fullmatch(r"(?:[a-zA-Z.-]+/\d{7}|\d{4}\.\d{4,5})", i):
            raise ValueError("Duplicate or invalid identifier")
        if not re.fullmatch(r"v[1-9]\d*", p["version"]) or not p["title"]:
            raise ValueError("Missing title or version")
        if (p["match"] == "title") != bool(FAMILY.search(p["title"])):
            raise ValueError("Incorrect title flag")
        if not set(p["topics"]) <= set(TOPICS):
            raise ValueError("Unknown tag")
        unique[i] = p
    if inspect(papers) != snapshot["index"]:
        raise ValueError("Search totals changed")
    missing = set()
    for src, items in citations.items():
        if len(items) != snapshot["links"][src]["records"] or items != sorted(set(items)):
            raise ValueError("Inconsistent citation count")
        if set(items) & unique.keys() != {i for i, p in unique.items() if src in p["sources"]}:
            raise ValueError("Missing citation")
        missing.update(set(items) - unique.keys())
    if sorted(missing) != snapshot["missing"]:
        raise ValueError("Unaccounted references")
    if archive:
        if digest(archive) != snapshot["kaggle"]["sha256"]:
            raise ValueError("Supply the pinned metadata release")
        n, replay, left = scan(archive, citations)
        if n != snapshot["kaggle"]["records"] or left != snapshot["missing"] or replay != papers:
            raise ValueError("The full scan did not reproduce the index")
    return papers


def projects(papers):
    src = ROOT / "projects.jsonl"
    data = lines(src)
    info = books(ROOT / "screen.json")
    if info["projects"] != len(data) or info["project_sha256"] != digest(src):
        raise ValueError("Check the project selection")
    if (
        sum(bool(r["files"]) for r in data) != info["projects_with_files"]
        or sum(len(r["files"]) for r in data) != info["file_pointers"]
    ):
        raise ValueError("Unexpected number of source references")
    names = set()
    known = {r["id"] for r in papers}
    for r in data:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", r["name"]) or r["name"].lower() in names:
            raise ValueError("Invalid or duplicate repository")
        names.add(r["name"].lower())
        if not re.fullmatch("[0-9a-f]{40}", r["commit"]):
            raise ValueError("Unpinned link")
        if not set(r["papers"]) <= known or not set(r["topics"]) <= set(TOPICS):
            raise ValueError("Check project tags or references")
        for f in r["files"]:
            if not re.fullmatch(r"[\w./ -]+", f) or ".." in f or f.startswith("/"):
                raise ValueError("Invalid source pointer")
    return data


def search(papers, code, args):
    for kind, rows in (("papers", papers), ("code", code)):
        if args.only and args.only != kind:
            continue
        for r in rows:
            if args.titles and r.get("match") != "title":
                continue
            if not set(args.topic) <= set(r["topics"]):
                continue
            words = json.dumps(r, ensure_ascii=False).casefold()
            if not all(w.casefold() in words for w in args.terms):
                continue
            if kind == "code":
                yield f"{r['name']}  https://github.com/{r['name']}/tree/{r['commit']}"
            else:
                yield f"{r['date']}  {r['title']}  https://arxiv.org/abs/{r['id']}{r['version']}"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("terms", nargs="*", help="Require each text fragment, case insensitive")
    a.add_argument("--only", choices=("papers", "code"))
    a.add_argument(
        "--titles", action="store_true", help="Papers with a family keyword in the title"
    )
    a.add_argument("--topic", choices=sorted(TOPICS), action="append", default=[])
    a.add_argument(
        "--limit", type=int, default=25, help="Number of printed matches. Zero prints all."
    )
    a.add_argument("--check", action="store_true", help="Verify local files without listing items")
    a.add_argument(
        "--rebuild", type=Path, help="Repeat the full scan using the pinned arXiv metadata ZIP"
    )
    args = a.parse_args()
    if args.limit < 0:
        a.error("Use a nonnegative limit")
    papers = check(args.rebuild)
    code = projects(papers)
    if args.check or args.rebuild:
        print(f"Verified {len(papers)} papers and {len(code)} pinned projects")
        return
    matches = list(search(papers, code, args))
    for item in matches[: args.limit or None]:
        print(item)
    print(f"{len(matches)} matches")


if __name__ == "__main__":
    main()
