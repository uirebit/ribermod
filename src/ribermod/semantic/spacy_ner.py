"""spaCy-based NER extractor.

Uses a pre-trained spaCy pipeline to recognize named entities (ORG, LOC,
DATE, MONEY, ...) and maps them to the four SROIE fields where possible.

Requires the ``[spacy]`` extra. The first time an ``SpacyNerExtractor`` is
instantiated, the model declared in ``config['model']`` is loaded lazily
(default: ``en_core_web_sm``); it must have been downloaded previously::

    python -m spacy download en_core_web_sm
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.semantic import (
    Entity,
    ExtractedField,
    SemanticMetadata,
    SemanticOutput,
)
from ribermod.semantic.base import SemanticAnalyzer


DEFAULT_CONFIG: dict[str, Any] = {
    "model": "en_core_web_sm",
}


class SpacyNerExtractor(SemanticAnalyzer):
    """Extract fields and entities using a spaCy NER pipeline.

    Maps spaCy entity labels to SROIE fields as follows:

    * ``ORG`` -> ``company``
    * ``GPE`` or ``LOC`` -> contributes to ``address``
    * ``DATE`` -> ``date``
    * ``MONEY`` -> contributes to ``total``

    For fields with multiple candidates the one with highest heuristic score
    (first occurrence for ``company``, rightmost/largest for ``total``) is
    chosen.

    Current iteration is a scaffold: the full implementation is deferred to
    the experimental phase. The class raises ``NotImplementedError`` so that
    mistakes surface immediately instead of producing silent zeros.
    """

    name = "spacy_ner_extractor"
    version = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})
        self._nlp: Any = None

    def _get_nlp(self) -> Any:  # pragma: no cover
        if self._nlp is None:
            try:
                import spacy
            except ImportError as e:
                raise ImportError(
                    "SpacyNerExtractor requires spacy. Install with: "
                    'pip install "ribermod[spacy]" '
                    "and then: python -m spacy download " + self.config["model"]
                ) from e
            self._nlp = spacy.load(self.config["model"])
        return self._nlp

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        raise NotImplementedError(
            "spaCy NER extraction will be implemented in a later iteration. "
            "Use RegexExtractor as baseline for now."
        )

    # Reference shape of the future implementation, kept as documentation:
    def _future_reference(  # pragma: no cover
        self, normalized_text: NormalizedText, run_id: str | None
    ) -> SemanticOutput:
        nlp = self._get_nlp()
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)
        doc = nlp(full_text)

        entities = [
            Entity(
                text=ent.text,
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
            )
            for ent in doc.ents
        ]

        fields: dict[str, ExtractedField] = {
            "company": ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            ),
            "address": ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            ),
            "date": ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            ),
            "total": ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            ),
        }
        # ... mapping logic goes here

        return SemanticOutput(
            document_id=normalized_text.document_id,
            extracted_fields=fields,
            entities=entities,
            metadata=SemanticMetadata(
                analyzer_name=self.name,
                analyzer_version=self.version,
                analyzer_config=self.config,
                processed_at=datetime.now(timezone.utc),
                run_id=run_id,
            ),
        )
