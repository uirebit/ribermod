"""Ingester for PDF documents.

Detects whether the PDF has an extractable text layer and preserves it for
OCR-bypass routing. Renders each page to a PIL image suitable for OCR.

Requires the optional ``[pdf]`` extra:
    pip install ribermod[pdf]
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ribermod.contracts.ingested import IngestedDocument, IngestionMetadata, Page
from ribermod.ingestion.base import Ingester


class PdfIngester(Ingester):
    """Load PDF documents and render pages to images.

    Placeholder implementation: full rendering logic will be added in a
    later iteration once the pdfplumber + pdf2image dependencies are
    required. For now, :meth:`ingest` raises ``NotImplementedError`` so
    attempts to use it surface clearly, while :meth:`supports` still works
    to allow the orchestrator to route correctly.
    """

    name = "pdf_ingester"
    version = "0.1.0"

    def supports(self, source_path: Path) -> bool:
        return source_path.suffix.lower() == ".pdf"

    def ingest(self, source_path: Path, run_id: str | None = None) -> IngestedDocument:
        # Placeholder to keep the pipeline shape consistent while PDF support is
        # being implemented. Importing pdfplumber/pdf2image at module load time
        # would force users to install the [pdf] extra even when using only
        # image-based datasets such as SROIE.
        raise NotImplementedError(
            "PDF ingestion not yet implemented. For now, convert the PDF to "
            "images and use ImageIngester. A full implementation using "
            "pdfplumber + pdf2image is planned."
        )

    # Reference signature for the future implementation, kept as a reminder:
    def _future_reference(self, source_path: Path, run_id: str | None) -> IngestedDocument:  # pragma: no cover
        # pages = []
        # with pdfplumber.open(source_path) as pdf:
        #     for i, p in enumerate(pdf.pages, start=1):
        #         native = p.extract_text()
        #         image_path = render_page_to_png(p, out_dir)
        #         pages.append(Page(...))
        metadata = IngestionMetadata(
            ingester_name=self.name,
            ingester_version=self.version,
            ingested_at=datetime.now(timezone.utc),
            run_id=run_id,
        )
        return IngestedDocument(
            document_id=source_path.stem,
            source_path=str(source_path.resolve()),
            source_format="pdf",
            pages=[],  # would be populated
            metadata=metadata,
        )
