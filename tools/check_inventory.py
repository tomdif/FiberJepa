"""Match the human-readable research catalog to the receipts in this checkout."""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__:
    from .artifacts import BASE, CATALOG, catalog
else:
    from artifacts import BASE, CATALOG, catalog

START = "<!-- inventory -->"
END = "<!-- end inventory -->"


def inventory(records: dict) -> str:
    payloads = [key for record in records.values() for key in record["files"]]
    weights = sum(path.endswith(".pt") for path in payloads)
    size = sum(r["bytes"] for r in records.values()) / 1e6
    expanded = sum(r["expanded_bytes"] for r in records.values()) / 1e9
    lines = [
        f"{len(records)} ZIP archives contain **{len(payloads):,} files** including **{weights} "
        f"PyTorch checkpoints**. Downloading all of them takes {size:,.1f} MB. The installed "
        f"files occupy {expanded:.2f} GB. Counts include controls and exploratory models. "
        "The three primary Pro checkpoints are separate.",
        "",
        "| Download | MB | Files | Contents | Digests |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for name, record in records.items():
        link = f"{BASE}/{record['tag']}/{record['asset']}"
        size = record["bytes"] / 1e6
        count = len(record["files"])
        lines.append(
            f"| [{name}]({link}) | {size:,.1f} | {count:,} | {record['title']} | "
            f"[SHA-256]({name}.json) |"
        )
    return "\n".join(lines)


def update(path: Path, records: dict, write: bool = False) -> None:
    current = path.read_text(encoding="utf-8")
    if current.count(START) != 1 or current.count(END) != 1:
        raise ValueError("Expected exactly one delimited inventory")
    before, rest = current.split(START)
    _, after = rest.split(END)
    expected = f"{before}{START}\n{inventory(records)}\n{END}{after}"
    if write:
        path.write_text(expected, encoding="utf-8")
    elif current != expected:
        raise ValueError(
            "Inventory differs from manifests. Run python tools/check_inventory.py --write"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Refresh only the inventory table")
    records = catalog()
    update(CATALOG / "README.md", records, p.parse_args().write)
    print(f"Verified {len(records)} research archive manifests and the download table.")
