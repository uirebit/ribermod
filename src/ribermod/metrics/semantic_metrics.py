"""Semantic evaluation metrics: precision, recall and F1 per field.

For each field we compute:

* **true positives** (TP): predicted value matches ground truth
* **false positives** (FP): predicted value is wrong or extracted when none expected
* **false negatives** (FN): not predicted but expected

From these we derive precision, recall and F1 per field, and a macro-average
across all fields. Matching is done with configurable strategies to handle
benign OCR differences (whitespace, case, currency symbols, character-level
errors).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from ribermod.metrics.ocr_metrics import _levenshtein


def exact_match(predicted: Any, ground_truth: Any) -> bool:
    """Exact equality after stringification and stripping."""
    if predicted is None or ground_truth is None:
        return predicted is None and ground_truth is None
    return str(predicted).strip() == str(ground_truth).strip()


_WS = re.compile(r"\s+")


def normalized_match(predicted: Any, ground_truth: Any) -> bool:
    """Case-insensitive, whitespace-collapsed match.

    Recommended default for short string fields where OCR errors are not
    expected (e.g. ``date``). For longer fields with OCR noise (company,
    address) prefer :func:`fuzzy_match`.
    """
    if predicted is None or ground_truth is None:
        return predicted is None and ground_truth is None
    p = _WS.sub(" ", str(predicted)).strip().lower()
    g = _WS.sub(" ", str(ground_truth)).strip().lower()
    return p == g


def numeric_match(
    predicted: Any, ground_truth: Any, tolerance: float = 0.01
) -> bool:
    """Match two values interpreted as floats, within a tolerance.

    Handles both ``1234,56`` and ``1234.56``. Useful for the ``total`` field
    where trailing zeros or decimal separators may vary.
    """
    if predicted is None or ground_truth is None:
        return predicted is None and ground_truth is None
    try:
        p = float(str(predicted).replace(",", "."))
        g = float(str(ground_truth).replace(",", "."))
    except (ValueError, TypeError):
        return False
    return abs(p - g) <= tolerance


# Characters we strip before fuzzy comparison -- purely cosmetic differences
# that should never count as edits.
_FUZZY_STRIP = re.compile(r"[^\w\s]")


def fuzzy_match(
    predicted: Any,
    ground_truth: Any,
    tolerance: float = 0.15,
) -> bool:
    """Normalized-Levenshtein fuzzy match for noisy long strings.

    Computes::

        distance = levenshtein(a, b) / max(len(a), len(b))

    where both strings are first lowercased, whitespace-collapsed, and
    stripped of punctuation. Returns True if ``distance <= tolerance``.

    Default tolerance ``0.15`` means up to ~15% character-level edits are
    tolerated. Tune upward for longer, noisier fields (``0.20`` for
    address), downward for cleaner short fields (``0.05`` for IDs).

    Handles ``None`` symmetrically: ``fuzzy_match(None, None) == True``.
    """
    if predicted is None or ground_truth is None:
        return predicted is None and ground_truth is None

    def canon(s: str) -> str:
        s = _WS.sub(" ", s).strip().lower()
        s = _FUZZY_STRIP.sub(" ", s)
        s = _WS.sub(" ", s).strip()
        return s

    p = canon(str(predicted))
    g = canon(str(ground_truth))

    if not p and not g:
        return True
    longer = max(len(p), len(g))
    if longer == 0:
        return True  # both empty after canonicalization

    distance = _levenshtein(p, g) / longer
    return distance <= tolerance


@dataclass(frozen=True)
class FieldScore:
    """Precision, recall and F1 for a single field across a corpus."""

    field: str
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p = self.precision
        r = self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "field": self.field,
            "tp": self.true_positives,
            "fp": self.false_positives,
            "fn": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def evaluate_field(
    field: str,
    predictions: list[Any],
    ground_truth: list[Any],
    match_fn: Callable[[Any, Any], bool] = normalized_match,
) -> FieldScore:
    """Evaluate a single field across a corpus.

    Parameters
    ----------
    field
        Field name (e.g. ``company``). Used only for labelling the result.
    predictions
        List of predicted values, one per document. ``None`` means "not extracted".
    ground_truth
        List of gold values aligned with ``predictions``. ``None`` means "no
        ground truth" (the field is absent in that document).
    match_fn
        Comparison function. Defaults to case-/whitespace-insensitive match.
        For noisy long fields, pass ``fuzzy_match`` or a lambda wrapping it
        with a custom tolerance::

            evaluate_field(
                "address", preds, golds,
                match_fn=lambda p, g: fuzzy_match(p, g, tolerance=0.20),
            )
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(
            f"predictions ({len(predictions)}) and ground_truth "
            f"({len(ground_truth)}) must have the same length"
        )

    tp = fp = fn = 0
    for pred, gold in zip(predictions, ground_truth, strict=True):
        if gold is None and pred is None:
            continue  # true negative: neither expected nor predicted
        if gold is None and pred is not None:
            fp += 1
        elif gold is not None and pred is None:
            fn += 1
        elif match_fn(pred, gold):
            tp += 1
        else:
            fp += 1
            fn += 1  # predicted wrong -> counts as both FP and FN

    return FieldScore(
        field=field,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )


def macro_f1(scores: list[FieldScore]) -> float:
    """Unweighted mean of per-field F1 scores."""
    if not scores:
        return 0.0
    return sum(s.f1 for s in scores) / len(scores)
