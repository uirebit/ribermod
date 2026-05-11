"""Tests for the semantic metrics module."""

from __future__ import annotations

import math

import pytest

from ribermod.metrics.semantic_metrics import (
    FieldScore,
    date_match,
    evaluate_field,
    exact_match,
    macro_f1,
    normalized_match,
    numeric_match,
)


def test_exact_match_strings() -> None:
    assert exact_match("ACME Corp", "ACME Corp")
    assert not exact_match("acme corp", "ACME Corp")


def test_exact_match_nones() -> None:
    assert exact_match(None, None)
    assert not exact_match(None, "x")
    assert not exact_match("x", None)


def test_normalized_match_handles_case_and_spaces() -> None:
    assert normalized_match("  Acme   Corp ", "acme corp")
    assert normalized_match("hello\nworld", "HELLO WORLD")


def test_numeric_match_separators_and_tolerance() -> None:
    assert numeric_match("12,50", "12.50")
    assert numeric_match("99.999", "100.00", tolerance=0.02)
    assert not numeric_match("10.00", "12.00")


def test_numeric_match_with_none() -> None:
    assert numeric_match(None, None)
    assert not numeric_match(None, 0)


def test_date_match_equivalent_formats() -> None:
    assert date_match("1/4/2019", "01-04-2019")
    assert date_match("01 Apr 2019", "01/04/2019")
    assert date_match("2019-04-01", "01/04/2019")
    assert date_match("01.04.19", "01/04/2019")


def test_date_match_distinguishes_real_differences() -> None:
    assert not date_match("01/04/2019", "02/04/2019")
    assert not date_match("01/04/2019", "01/05/2019")


def test_date_match_falls_back_to_normalized_when_unparseable() -> None:
    # Neither side parses as a date -> string comparison still applies.
    assert date_match("Q1 2019", "q1 2019")
    assert not date_match("Q1 2019", "Q2 2019")


def test_date_match_with_none() -> None:
    assert date_match(None, None)
    assert not date_match(None, "01/04/2019")
    assert not date_match("01/04/2019", None)


def test_evaluate_field_all_correct() -> None:
    score = evaluate_field("total", [10.0, 20.5, 5.0], [10.0, 20.5, 5.0], match_fn=numeric_match)
    assert score.true_positives == 3
    assert score.false_positives == 0
    assert score.false_negatives == 0
    assert score.precision == 1.0
    assert score.recall == 1.0
    assert score.f1 == 1.0


def test_evaluate_field_mixed() -> None:
    # 2 correct, 1 missing prediction (FN), 1 wrong prediction (FP+FN)
    predictions = ["Acme", None, "Wrong", "Widgets Inc"]
    ground_truth = ["Acme", "BetaCo", "Gamma", "Widgets Inc"]

    score = evaluate_field("company", predictions, ground_truth)

    assert score.true_positives == 2
    # "Wrong" vs "Gamma" -> FP + FN; None vs "BetaCo" -> FN only
    assert score.false_positives == 1
    assert score.false_negatives == 2
    assert math.isclose(score.precision, 2 / 3)
    assert math.isclose(score.recall, 2 / 4)


def test_evaluate_field_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        evaluate_field("x", ["a", "b"], ["a"])


def test_field_score_as_dict() -> None:
    s = FieldScore(field="total", true_positives=3, false_positives=1, false_negatives=2)
    d = s.as_dict()
    assert d["field"] == "total"
    assert d["tp"] == 3
    assert "precision" in d and "recall" in d and "f1" in d


def test_macro_f1_average() -> None:
    scores = [
        FieldScore(field="a", true_positives=1, false_positives=0, false_negatives=0),  # F1 = 1.0
        FieldScore(field="b", true_positives=1, false_positives=1, false_negatives=1),  # F1 = 0.5
    ]
    assert math.isclose(macro_f1(scores), 0.75)


def test_macro_f1_empty() -> None:
    assert macro_f1([]) == 0.0
