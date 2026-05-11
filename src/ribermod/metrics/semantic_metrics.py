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


_MONTHS: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_DATE_NUMERIC = re.compile(r"^\s*(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{1,4})\s*$")
_DATE_TEXT = re.compile(r"^\s*(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{2,4})\s*$")


def _expand_year(y: int) -> int:
    """Map a 2-digit year to a 4-digit one (00-69 -> 20xx, 70-99 -> 19xx)."""
    if y >= 100:
        return y
    return y + 2000 if y < 70 else y + 1900


def _parse_date(value: str) -> tuple[int, int, int] | None:
    """Parse a date string into a ``(year, month, day)`` tuple, or ``None``.

    Handles the formats that occur in SROIE: ``DD/MM/YYYY``, ``DD-MM-YYYY``,
    ``DD.MM.YYYY`` (and 2-digit-year variants), ``YYYY-MM-DD``, and
    ``DD Mon YYYY``. The numeric form is read day-first (the SROIE / European
    convention) unless the first component is unambiguously a 4-digit year.
    """
    m = _DATE_NUMERIC.match(value)
    if m:
        a, b, c = (int(g) for g in m.groups())
        if len(m.group(1)) == 4:  # YYYY-MM-DD
            year, month, day = a, b, c
        else:  # DD-MM-YY[YY]
            day, month, year = a, b, _expand_year(c)
        if 1 <= month <= 12 and 1 <= day <= 31:
            return (year, month, day)
        return None
    m = _DATE_TEXT.match(value)
    if m:
        day = int(m.group(1))
        month = _MONTHS.get(m.group(2).lower()[:3])
        year = _expand_year(int(m.group(3)))
        if month is not None and 1 <= day <= 31:
            return (year, month, day)
    return None


def date_match(predicted: Any, ground_truth: Any) -> bool:
    """Match two dates by calendar value, tolerating format differences.

    ``"1/4/2019"``, ``"01-04-2019"`` and ``"01 Apr 2019"`` all compare equal.
    When either side cannot be parsed as a date, falls back to
    :func:`normalized_match` so a string-equal pair still counts even in an
    unrecognized format. Handles ``None`` symmetrically.
    """
    if predicted is None or ground_truth is None:
        return predicted is None and ground_truth is None
    pp = _parse_date(str(predicted))
    gg = _parse_date(str(ground_truth))
    if pp is not None and gg is not None:
        return pp == gg
    return normalized_match(predicted, ground_truth)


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
