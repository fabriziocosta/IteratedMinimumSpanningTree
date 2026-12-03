#!/usr/bin/env python3
"""Download and package the 20 Newsgroups corpus for IMSTE Explorer."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sklearn.datasets import fetch_20newsgroups


def prepare(output: Path) -> tuple[int, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    removed_empty = 0
    count = 0
    fields = ("id", "text", "label", "category", "split")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split in ("train", "test"):
            corpus = fetch_20newsgroups(
                subset=split,
                remove=("headers", "footers", "quotes"),
                shuffle=False,
                download_if_missing=True,
            )
            for index, (document, target) in enumerate(zip(corpus.data, corpus.target)):
                text = document.replace("\x00", "").strip()
                if not text:
                    removed_empty += 1
                    continue
                writer.writerow({
                    "id": f"news20-{split}-{index:05d}",
                    "text": text,
                    "label": int(target),
                    "category": corpus.target_names[int(target)],
                    "split": split,
                })
                count += 1
    return count, removed_empty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "workspace" / "news20-text.csv",
        help="CSV output path (default: webapp/workspace/news20-text.csv)",
    )
    args = parser.parse_args()
    count, removed_empty = prepare(args.output)
    print(f"Wrote {count:,} documents to {args.output}")
    if removed_empty:
        print(f"Skipped {removed_empty:,} empty documents")
    print("Columns: id, text, label, category, split")


if __name__ == "__main__":
    main()
