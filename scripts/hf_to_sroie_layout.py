#!/usr/bin/env python
"""Convert the Hugging Face dataset 'rth/sroie-2019-v2' into the on-disk layout
expected by ribermod.

The Hugging Face dataset stores images, OCR annotations and entity fields inside
parquet files. This script unpacks them into the layout::

    data/sroie/
        train/
            img/<id>.jpg
            key/<id>.json    (entities: company, date, address, total)
            box/<id>.csv     (OCR ground truth with bounding boxes)
        test/
            img/<id>.jpg
            key/<id>.json
            box/<id>.csv

Usage::

    # If you already called load_dataset() with cache_dir='./data/sroie/raw'
    python scripts/hf_to_sroie_layout.py --dest data/sroie

    # If you want to re-download from HF into a fresh cache
    python scripts/hf_to_sroie_layout.py --dest data/sroie --download

Requires the ``datasets`` package::

    pip install datasets
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/sroie"),
        help="Destination root; train/ and test/ will be created inside it.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/sroie/raw"),
        help="Hugging Face cache directory where the parquet files live.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Force (re-)download from Hugging Face before conversion.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of documents per split (useful for smoke tests).",
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "error: the 'datasets' package is required.\n"
            "Install it with:  pip install datasets",
            file=sys.stderr,
        )
        return 2

    print(f"loading dataset from cache_dir={args.cache_dir} ...")
    ds = load_dataset(
        "rth/sroie-2019-v2",
        cache_dir=str(args.cache_dir),
        download_mode="force_redownload" if args.download else None,
    )

    splits = list(ds.keys())
    print(f"available splits: {splits}")

    for split in splits:
        out_root = args.dest / split
        img_dir = out_root / "img"
        key_dir = out_root / "key"
        box_dir = out_root / "box"
        for d in (img_dir, key_dir, box_dir):
            d.mkdir(parents=True, exist_ok=True)

        rows = ds[split]
        total = len(rows)
        if args.limit:
            total = min(total, args.limit)

        print(f"\n[{split}] exporting {total} records -> {out_root}")

        for i in range(total):
            record = rows[i]
            # Zero-padded 4-digit id gives a clean alphabetical sort
            doc_id = f"{i:04d}"

            # 1) Image
            image = record["image"]
            image_path = img_dir / f"{doc_id}.jpg"
            # Some HF images load as PIL in RGBA; convert to RGB for JPEG
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.save(image_path, format="JPEG", quality=95)

            # 2) Entity ground truth -> key/<doc_id>.json
            objects = record.get("objects") or {}
            entities = objects.get("entities") or {}
            key_path = key_dir / f"{doc_id}.json"
            key_path.write_text(
                json.dumps(entities, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # 3) OCR ground truth -> box/<doc_id>.csv
            # Each row contains the bbox corners (8 numbers) and the transcript.
            # HF stores bbox as [[xs_list], [ys_list]] per word, which we flatten.
            bboxes = objects.get("bbox") or []
            texts = objects.get("text") or []
            box_path = box_dir / f"{doc_id}.csv"
            with open(box_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                # No header -- match the SROIE format used in the literature
                for bb, tx in zip(bboxes, texts, strict=True):
                    if not bb or not tx:
                        continue
                    # bb[0] = list of 4 x values, bb[1] = list of 4 y values
                    try:
                        xs, ys = bb[0], bb[1]
                        row = [
                            xs[0], ys[0],
                            xs[1], ys[1],
                            xs[2], ys[2],
                            xs[3], ys[3],
                            tx,
                        ]
                    except (IndexError, TypeError):
                        continue
                    writer.writerow(row)

            if (i + 1) % 50 == 0 or (i + 1) == total:
                print(f"  [{split}] {i + 1}/{total}")

    print("\nDone. Layout summary:")
    for split in splits:
        root = args.dest / split
        for sub in ("img", "key", "box"):
            count = len(list((root / sub).glob("*")))
            print(f"  {root / sub}: {count} files")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
