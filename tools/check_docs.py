"""Validate relative Markdown links, Python examples and the shell entry points."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```(\w*)\n(.*?)^```\s*$", re.M | re.S)
LINK = re.compile(r"\]\(([^ \t\n)]+)\)")


def anchor(text: str):
    text = re.sub(r"[^\w\s-]", "", text.lower())
    return text.replace(" ", "-")


def check():
    documents = [
        *ROOT.glob("*.md"),
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "benchmarks").rglob("*.md"),
    ]
    errors = []
    count = 0
    for doc in documents:
        content = doc.read_text(encoding="utf-8")
        for lang, body in FENCE.findall(content):
            if lang == "python":
                ast.parse(body, filename=str(doc))
            if lang == "bash" and shutil.which("bash"):
                subprocess.run(["bash", "-n"], input=body, text=True, check=True)
        for link in LINK.findall(FENCE.sub("", content)):
            uri = urlsplit(link)
            if uri.scheme or uri.netloc:
                continue
            target = (doc.parent / unquote(uri.path)).resolve() if uri.path else doc
            count += 1
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"{doc.name} refers to a missing path {link}")
                continue
            if target.suffix == ".md" and uri.fragment:
                titles = re.findall(
                    r"^#{1,6} (.+)$", target.read_text(encoding="utf-8"), flags=re.M
                )
                if unquote(uri.fragment) not in {anchor(h) for h in titles}:
                    errors.append(f"{doc.name} refers to a missing section {link}")
    for path in (ROOT / "docs/assets").glob("*.svg"):
        ElementTree.parse(path)
    if shutil.which("bash"):
        for path in sorted((ROOT / "scripts").glob("*.sh")):
            subprocess.run(["bash", "-n", str(path)], check=True)
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Checked {count} internal links in {len(documents)} documents.")


if __name__ == "__main__":
    check()
