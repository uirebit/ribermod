"""Tesseract OCR engine adapter.

Tesseract (Smith, 2007) is the baseline open-source OCR engine. This adapter
uses the ``pytesseract`` Python binding, which must be installed via the
``[tesseract]`` extra, along with the Tesseract binary at the system level.

Confidence scores produced by Tesseract are in the [0, 100] range and are
normalized to [0, 1] here for cross-engine comparability.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from PIL import Image

from ribermod.contracts.ingested import IngestedDocument
from ribermod.contracts.ocr import BBox, OcrMetadata, OcrOutput, OcrPage, Word
from ribermod.ocr.base import OcrEngine


# Default Tesseract configuration. Can be overridden via YAML.
DEFAULT_CONFIG: dict[str, Any] = {
    "lang": "eng",
    "oem": 3,  # Default LSTM + legacy engine
    "psm": 6,  # Assume a single uniform block of text
}


class TesseractEngine(OcrEngine):
    """OCR engine backed by Tesseract (requires ``[tesseract]`` extra)."""

    name = "tesseract"
    version = "0.1.0"  # adapter version, not Tesseract binary version

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})

    def process(
        self, document: IngestedDocument, run_id: str | None = None
    ) -> OcrOutput:
        try:
            import pytesseract
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "TesseractEngine requires pytesseract. Install with: "
                'pip install "ribermod[tesseract]"'
            ) from e

        tess_config = f"--oem {self.config['oem']} --psm {self.config['psm']}"
        engine_version = str(pytesseract.get_tesseract_version())

        start = time.perf_counter()
        pages: list[OcrPage] = []

        for page in document.pages:
            with Image.open(page.image_path) as img:
                full_text = pytesseract.image_to_string(
                    img, lang=self.config["lang"], config=tess_config
                )
                data = pytesseract.image_to_data(
                    img,
                    lang=self.config["lang"],
                    config=tess_config,
                    output_type=pytesseract.Output.DICT,
                )

            words: list[Word] = []
            for i, text in enumerate(data["text"]):
                if not text.strip():
                    continue
                # Tesseract conf is -1 for non-text blocks; 0-100 otherwise
                raw_conf = float(data["conf"][i])
                if raw_conf < 0:
                    continue
                words.append(
                    Word(
                        text=text,
                        bbox=BBox(
                            x0=float(data["left"][i]),
                            y0=float(data["top"][i]),
                            x1=float(data["left"][i] + data["width"][i]),
                            y1=float(data["top"][i] + data["height"][i]),
                        ),
                        confidence=raw_conf / 100.0,  # normalize 0-100 to 0-1
                        line_id=int(data["line_num"][i]),
                    )
                )

            pages.append(
                OcrPage(
                    page_number=page.page_number,
                    full_text=full_text.strip(),
                    words=words,
                )
            )

        elapsed = time.perf_counter() - start

        metadata = OcrMetadata(
            engine_name="tesseract",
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
