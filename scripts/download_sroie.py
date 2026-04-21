#!/usr/bin/env python
"""Download the SROIE dataset.

The SROIE (Scanned Receipts OCR and Information Extraction) dataset was
introduced in the ICDAR 2019 competition (Huang et al., 2019). It is
publicly available under a license compatible with academic use.

At the time of writing, the dataset is not distributed from a single
canonical URL, so this script asks the user to provide a local path to a
pre-downloaded copy and then lays it out in the expected structure under
``data/sroie/``.

Usage::

    python scripts/download_sroie.py --source /path/to/downloaded_sroie/

Expected final structure::

    data/sroie/
        train/
            img/         <- scanned images (.jpg)
            box/         <- OCR ground truth (.txt, per-line bbox + text)
            entities/    <- structured fields ground truth (.txt, JSON lines)
        test/
            img/
            box/
            entities/
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


EXPECTED_SUBDIRS = ("train", "test")


def layout_dataset(source: Path, dest: Path) -> None:
    if not source.exists():
        sys.exit(f"error: source path {source} does not exist")
    dest.mkdir(parents=True, exist_ok=True)

    # Very permissive layout detection: if the source already contains a
    # train/test split, mirror it. Otherwise just copy the source as train.
    source_has_split = all((source / sub).exists() for sub in EXPECTED_SUBDIRS)
    if source_has_split:
        for sub in EXPECTED_SUBDIRS:
            _copy_tree(source / sub, dest / sub)
    else:
        print(
            f"warning: {source} does not contain a train/test split; "
            f"copying everything under {dest/'train'}/",
            file=sys.stderr,
        )
        _copy_tree(source, dest / "train")


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        print(f"skipping copy: {dst} already exists", file=sys.stderr)
        return
    print(f"copying {src} -> {dst}")
    shutil.copytree(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to a local copy of the SROIE dataset.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/sroie"),
        help="Destination directory (default: data/sroie).",
    )
    args = parser.parse_args()
    layout_dataset(args.source, args.dest)
    print("done.")


if __name__ == "__main__":
    main()
