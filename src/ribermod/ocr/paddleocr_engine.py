"""PaddleOCR engine adapter.

PaddleOCR (Du et al., 2020) is a modern deep-learning based OCR built on
PaddlePaddle, combining a detection stage (DB / Differentiable Binarization)
with a recognition stage (SVTR / CRNN) and an optional angle classifier.

Confidence scores are returned natively in [0, 1].

Requires the optional ``[paddleocr]`` extra, which pulls in ``paddleocr`` and
``paddlepaddle``.

Like EasyOCR, PaddleOCR returns line-level detections (a quadrilateral around
each detected text region together with the recognized text). For consistency
with the rest of the pipeline we treat each detection as a single ``Word``
entry whose ``bbox`` is the axis-aligned bounding box of the quadrilateral,
and we reconstruct ``line_id`` by vertical clustering on bbox centers using
the same helper as the EasyOCR adapter, so downstream segmentation behaves
identically.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.ingested import IngestedDocument
from ribermod.contracts.ocr import BBox, OcrMetadata, OcrOutput, OcrPage, Word
from ribermod.ocr.base import OcrEngine
from ribermod.ocr.easyocr_engine import _assign_line_ids


DEFAULT_CONFIG: dict[str, Any] = {
    "lang": "en",
    # Run angle classifier (corrects 90/180/270 deg rotated text). Adds ~5-10%
    # to runtime; recommended on receipts where headers may be rotated.
    "use_angle_cls": True,
    # CPU vs GPU. Keep CPU default for laptop-friendly reproducibility.
    "use_gpu": False,
    # Detection box score threshold. Lower => more recall, more noise.
    "det_db_box_thresh": 0.5,
    # Same vertical-line-clustering tolerance as the EasyOCR adapter.
    "line_merge_tolerance": 0.5,
    # Suppress PaddleOCR's verbose stdout banner on first run.
    "show_log": False,
}


def _quad_to_bbox(corners: Any) -> BBox:
    """Convert a 4-corner quadrilateral to an axis-aligned BBox.

    PaddleOCR returns each detection's polygon as
    ``[[x0,y0], [x1,y1], [x2,y2], [x3,y3]]`` in clockwise order from
    top-left. We collapse to the bounding box for parity with the rest of
    the pipeline (the Word contract expects an axis-aligned BBox).
    """
    xs = [float(c[0]) for c in corners]
    ys = [float(c[1]) for c in corners]
    return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))


class PaddleOcrEngine(OcrEngine):
    """OCR engine backed by PaddleOCR with vertical line-clustering."""

    name = "paddleocr"
    version = "0.1.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})
        self._ocr: Any = None  # lazy-initialised on first process()

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "PaddleOcrEngine requires paddleocr. Install with: "
                    'pip install "ribermod[paddleocr]"'
                ) from e
            self._ocr = PaddleOCR(
                lang=self.config["lang"],
                use_angle_cls=self.config["use_angle_cls"],
                use_gpu=self.config["use_gpu"],
                det_db_box_thresh=self.config["det_db_box_thresh"],
                show_log=self.config["show_log"],
            )
        return self._ocr

    def process(
        self, document: IngestedDocument, run_id: str | None = None
    ) -> OcrOutput:
        ocr = self._get_ocr()

        try:
            from importlib.metadata import version as pkg_version

            engine_version = pkg_version("paddleocr")
        except Exception:  # pragma: no cover
            engine_version = "unknown"

        start = time.perf_counter()
        pages: list[OcrPage] = []

        for page in document.pages:
            # PaddleOCR returns a nested list: [[ [corners, (text, conf)], ... ]]
            # The outer list is one element per input image; we pass single
            # paths so we unwrap [0]. Newer versions sometimes return None
            # if no detections were found.
            raw = ocr.ocr(str(page.image_path), cls=self.config["use_angle_cls"])
            if not raw:
                detections: list[Any] = []
            else:
                detections = raw[0] or []

            # First pass: collect text + bbox + conf, skip empty
            collected: list[tuple[str, BBox, float]] = []
            for det in detections:
                corners, txt_conf = det[0], det[1]
                text = str(txt_conf[0]) if isinstance(txt_conf, (list, tuple)) else ""
                conf = (
                    float(txt_conf[1])
                    if isinstance(txt_conf, (list, tuple)) and len(txt_conf) >= 2
                    else 0.0
                )
                if not text.strip():
                    continue
                collected.append((text, _quad_to_bbox(corners), conf))

            # Second pass: vertical line clustering (same algorithm as EasyOCR)
            ordered = _assign_line_ids(
                collected, tolerance_ratio=self.config["line_merge_tolerance"]
            )

            words: list[Word] = [
                Word(text=t, bbox=b, confidence=c, line_id=lid)
                for t, b, c, lid in ordered
            ]

            # Reconstruct full_text line-by-line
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
            engine_name="paddleocr",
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
