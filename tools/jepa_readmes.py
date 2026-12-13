"""Verify the second GitHub screen and follow its arXiv links. Standard library."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import time
import zipfile
from collections import Counter
from pathlib import Path

if __package__:
    from .jepa_index import ROOT, SNAPSHOT, books, digest, lines, paper
else:
    from jepa_index import ROOT, SNAPSHOT, books, digest, lines, paper

TAGS = {
    "action": r"\b(?:roboti?c?s?|dynamics|action[s]?[- ]condition\w+|plan(?:ner|ning)|control|mpc|push[- ]?t|manipulation|visuomotor|counterfactual)\b",
    "grip": r"\b(?:tactile|propriocept\w+|contact|torque|force.sensor\w+|friction|grasping|slip|mass|deformation|viscoelastic)\b",
    "model": r"predictor|masked.patch|self.supervis\w+|encoder|representation.learning|world.model|latent.space|latent.dynamics|sigreg",
    "jepa": r"(?<![\w])[a-z]*jepa(?:s|[0-9]*)(?![a-z])|joint[ -]embedding[ -]predict\w+|le[- _]?world[- _]?model|lewm\b",
    "learn": r"(?:train\.py|pretrain|trainer\(|loss\.backward|train(ing)? loop|\.fit\(|optimizer|hyperparam|latent dimension|checkpoint|architecture)",
}
SOURCES = ROOT / "readmes.jsonl"
NEIGHBORS = ROOT / "neighbors.jsonl"


def extract(text):
    tags = sorted(k for k, v in TAGS.items() if re.search(v, text, re.I))
    refs = sorted(set(re.findall(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", text, re.I)))
    return tags, refs


def available(rows, receipt):
    """Reject duplicate or off-receipt IDs including forks."""
    ids = {i for parts in receipt["queries"].values() for chunk in parts for i in chunk[3]}
    valid = ids - set(receipt["forks"])
    seen = set()
    for r in rows:
        if r["id"] not in valid or r["name"].casefold() in seen:
            raise ValueError("Invalid repository")
        valid.remove(r["id"])
        seen.add(r["name"].casefold())
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", r["name"]):
            raise ValueError("Invalid repository name")
        if r.get("unavailable") is True:
            if set(r) != {"name", "id", "unavailable"}:
                raise ValueError("Unexpected missing row")
            continue
        if (
            not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", r["blob"])
            or not 0 <= r["size"] <= 1050000
        ):
            raise ValueError("Invalid blob record")
        if r["tags"] != sorted(set(r["tags"]) & set(TAGS)):
            raise ValueError("Invalid tags")
        if r["papers"] != sorted(set(r["papers"])) or any(
            not re.fullmatch(r"\d{4}\.\d{4,5}", x) for x in r["papers"]
        ):
            raise ValueError("Invalid paper links")
        yield r


def links(ok):
    return {k for r in ok for k in r["papers"]}


def follow(ids, archive):
    """Read only linked metadata. Keep the original paper list unchanged."""
    out = []
    with zipfile.ZipFile(archive) as z, z.open(SNAPSHOT) as stream:
        for line in stream:
            item = json.loads(line)
            if item["id"] in ids:
                out.append(paper(item, ["readme"]))
    return sorted(out, key=lambda r: (r["date"], r["id"]), reverse=True)


def report(rows, ok, core, related):
    known = {r["id"] for r in core}
    near = {r["id"] for r in related}
    refs = links(ok)
    if known & near or near - refs or len(near) != len(related):
        raise ValueError("Unlinked or duplicate background paper")
    return dict(
        searched=len(rows),
        readable=len(ok),
        unavailable=len(rows) - len(ok),
        blobs=len({r["blob"] for r in ok}),
        keywords=dict(Counter(v for r in ok for v in r["tags"])),
        four_terms=sum({"jepa", "action", "model", "grip"} <= set(r["tags"]) for r in ok),
        links=len(refs),
        core=len(refs & known),
        background=len(near),
        unresolved=sorted(refs - known - near),
    )


def verify(archive=None):
    meta = books(ROOT / "readmes.json")
    rows = lines(SOURCES)
    ok = list(available(rows, books(ROOT / "github.json")))
    neighbors = lines(NEIGHBORS)
    if digest(SOURCES) != meta["readme_sha256"] or digest(NEIGHBORS) != meta["neighbors_sha256"]:
        raise ValueError("Snapshot changed")
    core = lines(ROOT / "papers.jsonl")
    if report(rows, ok, core, neighbors) != meta["summary"]:
        raise ValueError("Unexpected counts")
    if archive is not None:
        match = follow(links(ok) - {r["id"] for r in core}, archive)
        if match != neighbors:
            raise ValueError("Different bibliography")
    return ok


def audit(r):
    """Check one exact public blob through gh. Never write or execute its content."""
    path = f"repositories/{int(r['id'])}/git/blobs/{r['blob']}"
    raw = subprocess.check_output(["gh", "api", "-X", "GET", path], timeout=90)
    doc = base64.b64decode(json.loads(raw)["content"])
    algorithm = hashlib.sha1 if len(r["blob"]) == 40 else hashlib.sha256
    key = algorithm(f"blob {len(doc)}\0".encode() + doc, usedforsecurity=False).hexdigest()
    if key != r["blob"] or len(doc) != r["size"]:
        raise ValueError("Different Git object")
    if extract(doc.decode("utf-8", errors="replace")) != (r["tags"], r["papers"]):
        raise ValueError("Different matches")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rebuild", type=Path)
    cli.add_argument("--tag", choices=sorted(TAGS), action="append", default=[])
    cli.add_argument("--link", help="Show repositories citing this arXiv ID")
    cli.add_argument(
        "--check-blob", type=int, nargs="+", metavar="ID", help="Opt into gh network requests"
    )
    args = cli.parse_args()
    ok = verify(args.rebuild)
    print(f"Verified {len(ok)} README records")
    if args.check_blob:
        index = {r["id"]: r for r in ok}
        for i in args.check_blob:
            audit(index[i])
            print("Checked", i, index[i]["name"])
            time.sleep(1.0)
    if args.tag or args.link:
        for r in ok:
            if set(args.tag) <= set(r["tags"]) and (not args.link or args.link in r["papers"]):
                print(r["id"], r["name"], "https://github.com/" + r["name"])


if __name__ == "__main__":
    main()
