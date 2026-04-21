"""EasyOCR engine adapter.

EasyOCR (JaidedAI, 2020) is a deep-learning based OCR built on PyTorch.
Confidence scores are already in [0, 1].

Requires the optional ``[easyocr]`` extra, which pulls in EasyOCR and torch.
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
}


class EasyOcrEngine(OcrEngine):
    """OCR engine backed by EasyOCR."""

    name = "easyocr"
    version = "0.1.0"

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

        # easyocr does not expose a version constant; record package version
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

            words: list[Word] = []
            full_parts: list[str] = []
            for item in raw:
                corners, text, conf = item
                if not text.strip():
                    continue
                xs = [float(c[0]) for c in corners]
                ys = [float(c[1]) for c in corners]
                words.append(
                    Word(
                        text=text,
                        bbox=BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys)),
                        confidence=float(conf),  # already in [0, 1]
                    )
                )
                full_parts.append(text)

            pages.append(
                OcrPage(
                    page_number=page.page_number,
                    full_text="\n".join(full_parts),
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
