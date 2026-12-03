"""Pack MNIST images for upload to IMSTE Explorer."""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with `features` and `labels` arrays")
    parser.add_argument("output", type=Path, help="Destination ZIP file")
    parser.add_argument("--per-class", type=int, default=100, help="Images to sample per digit (default: 100)")
    parser.add_argument("--all", action="store_true", help="Include every row in the input dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")

    with np.load(args.input) as source:
        features = np.asarray(source["features"])
        labels = np.asarray(source["labels"])
    side = int(np.sqrt(features.shape[1])) if features.ndim == 2 else 0
    if side * side != (features.shape[1] if features.ndim == 2 else 0):
        parser.error("Expected flattened square images in the `features` array.")
    if len(features) != len(labels):
        parser.error("Feature and label counts do not match.")

    if args.all:
        selected = range(len(features))
    else:
        rng = np.random.default_rng(args.seed)
        sampled = []
        for label in np.unique(labels):
            candidates = np.flatnonzero(labels == label)
            if len(candidates) < args.per_class:
                parser.error(f"Class {label} contains only {len(candidates)} rows.")
            sampled.extend(rng.choice(candidates, size=args.per_class, replace=False).tolist())
        selected = sorted(sampled)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        manifest = io.StringIO(newline="")
        writer = csv.DictWriter(manifest, fieldnames=["id", "label", "path"])
        writer.writeheader()
        for row_index in selected:
            item_id = f"mnist-{row_index:05d}"
            relative_path = f"images/{item_id}.png"
            pixels = np.clip(features[row_index].reshape(side, side), 0, 255).astype(np.uint8)
            output = io.BytesIO()
            Image.fromarray(pixels, mode="L").save(output, format="PNG")
            archive.writestr(relative_path, output.getvalue())
            writer.writerow({"id": item_id, "label": int(labels[row_index]), "path": relative_path})
        archive.writestr("manifest.csv", manifest.getvalue().encode("utf-8"))
    print(f"Wrote {len(selected)} MNIST images to {args.output}")


if __name__ == "__main__":
    main()
