"""EasyOCR engine adapter.

EasyOCR (JaidedAI, 2020) is a deep-learning based OCR built on PyTorch.
Confidence scores are already in [0, 1].

Requires the optional ``[easyocr]`` extra, which pulls in EasyOCR and torch.

Important: EasyOCR returns word boxes without line structure. This adapter
reconstructs ``line_id`` by vertical clustering on bbox centers so that
downstream normalization (which groups words by ``line_id`` into segments)
produces a readable line-structured ``full_text``. Without this step the
full_text would be word-salad and anchor-based extractors would fail.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.ingested import IngestedDocument
from ribermod.contracts.ocr import BBox, OcrMetadata, OcrOutput, OcrPage, Word
from ribermod.ocr.base import OcrEngine


DEFAULT_CONFIG: dict[str, Any] = {
    "languages": ["en"],
    "gpu": False,  # CPU by default to keep behavior predictable on laptops
    # Fraction of a word's height by which two words' vertical centers may
    # differ to be considered on the same line. 0.5 is generous enough to
    # absorb small baseline variations without merging adjacent lines.
    "line_merge_tolerance": 0.5,
}


def _assign_line_ids(
    words_with_bbox: list[tuple[str, BBox, float]],
    tolerance_ratio: float = 0.5,
) -> list[tuple[str, BBox, float, int]]:
    """Assign a ``line_id`` to each word based on vertical clustering.

    Algorithm: sort words top-to-bottom; walk through and assign each word
    to the current line if its vertical center is within
    ``tolerance_ratio * line_height`` of the current line's average center;
    otherwise open a new line. Within each line, words are sorted
    left-to-right.

    Returns the list re-ordered in reading order (top-to-bottom,
    left-to-right) with ``line_id`` appended.
    """
    if not words_with_bbox:
        return []

    # Sort by vertical center
    indexed = [(i, (w, b, c)) for i, (w, b, c) in enumerate(words_with_bbox)]
    indexed.sort(key=lambda t: (t[1][1].y0 + t[1][1].y1) / 2)

    lines: list[list[tuple[str, BBox, float]]] = []
    current_line: list[tuple[str, BBox, float]] = []
    current_center_sum = 0.0

    for _, (text, bbox, conf) in indexed:
        center_y = (bbox.y0 + bbox.y1) / 2
        height = max(bbox.y1 - bbox.y0, 1.0)
        tol = tolerance_ratio * height

        if not current_line:
            current_line.append((text, bbox, conf))
            current_center_sum = center_y
        else:
            avg_center = current_center_sum / len(current_line)
            if abs(center_y - avg_center) <= tol:
                current_line.append((text, bbox, conf))
                current_center_sum += center_y
            else:
                lines.append(current_line)
                current_line = [(text, bbox, conf)]
                current_center_sum = center_y
    if current_line:
        lines.append(current_line)

    # Sort each line left-to-right and emit with line_id
    out: list[tuple[str, BBox, float, int]] = []
    for line_id, line_words in enumerate(lines, start=1):
        line_words.sort(key=lambda t: t[1].x0)
        for text, bbox, conf in line_words:
            out.append((text, bbox, conf, line_id))

    return out


class EasyOcrEngine(OcrEngine):
    """OCR engine backed by EasyOCR with vertical line-clustering."""

    name = "easyocr"
    version = "0.2.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})
        self._reader: Any = None  # lazy-initialised on first process()

    def _get_reader(self) -> Any:
        if self._reader is None:
            try:
                import easyocr
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "EasyOcrEngine requires easyocr. Install with: "
                    'pip install "ribermod[easyocr]"'
                ) from e
            self._reader = easyocr.Reader(
                self.config["languages"], gpu=self.config["gpu"]
            )
        return self._reader

    def process(
        self, document: IngestedDocument, run_id: str | None = None
    ) -> OcrOutput:
        reader = self._get_reader()

        try:
            from importlib.metadata import version as pkg_version

            engine_version = pkg_version("easyocr")
        except Exception:  # pragma: no cover
            engine_version = "unknown"

        start = time.perf_counter()
        pages: list[OcrPage] = []

        for page in document.pages:
            # EasyOCR returns list of (bbox_corners, text, confidence)
            raw = reader.readtext(page.image_path)

            # First pass: collect text + bbox + conf, skip empty
            collected: list[tuple[str, BBox, float]] = []
            for item in raw:
                corners, text, conf = item
                if not text.strip():
                    continue
                xs = [float(c[0]) for c in corners]
                ys = [float(c[1]) for c in corners]
                collected.append(
                    (
                        text,
                        BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys)),
                        float(conf),
                    )
                )

            # Second pass: cluster into lines and order left-to-right
            ordered = _assign_line_ids(
                collected, tolerance_ratio=self.config["line_merge_tolerance"]
            )

            # Build Word objects with line_id
            words: list[Word] = [
                Word(text=t, bbox=b, confidence=c, line_id=lid)
                for t, b, c, lid in ordered
            ]

            # Reconstruct full_text line-by-line (newlines between different line_ids)
            full_lines: list[str] = []
            current_line_parts: list[str] = []
            current_line_id: int | None = None
            for t, _, _, lid in ordered:
                if current_line_id is None:
                    current_line_id = lid
                if lid != current_line_id:
                    full_lines.append(" ".join(current_line_parts))
                    current_line_parts = []
                    current_line_id = lid
                current_line_parts.append(t)
            if current_line_parts:
                full_lines.append(" ".join(current_line_parts))

            pages.append(
                OcrPage(
                    page_number=page.page_number,
                    full_text="\n".join(full_lines),
                    words=words,
                )
            )

        elapsed = time.perf_counter() - start

        metadata = OcrMetadata(
            engine_name="easyocr",
            engine_version=engine_version,
            engine_config=self.config,
            processed_at=datetime.now(timezone.utc),
            processing_time_seconds=elapsed,
            run_id=run_id,
        )

        return OcrOutput(
            document_id=document.document_id,
            pages=pages,
            metadata=metadata,
        )
