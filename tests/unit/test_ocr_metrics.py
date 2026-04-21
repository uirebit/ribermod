"""Tests for the OCR metrics module."""

from __future__ import annotations

import math

import pytest

from ribermod.metrics.ocr_metrics import (
    _levenshtein,
    cer,
    corpus_cer,
    corpus_wer,
    wer,
)


def test_levenshtein_identical_is_zero() -> None:
    assert _levenshtein("abc", "abc") == 0
    assert _levenshtein(("a", "b"), ("a", "b")) == 0


def test_levenshtein_classic_examples() -> None:
    # Classic: kitten -> sitting requires 3 edits
    assert _levenshtein("kitten", "sitting") == 3
    # Empty to non-empty is len(other)
    assert _levenshtein("", "abcd") == 4
    assert _levenshtein("abcd", "") == 4


def test_cer_exact_match_is_zero() -> None:
    assert cer("HELLO WORLD", "HELLO WORLD") == 0.0


def test_cer_one_substitution() -> None:
    # 1 edit / 5 chars = 0.2
    assert math.isclose(cer("hello", "heXlo"), 0.2)


def test_cer_both_empty_is_zero() -> None:
    assert cer("", "") == 0.0


def test_cer_empty_reference_non_empty_hypothesis_is_one() -> None:
    assert cer("", "something") == 1.0


def test_wer_exact_match_is_zero() -> None:
    assert wer("the quick brown fox", "the quick brown fox") == 0.0


def test_wer_one_word_wrong() -> None:
    # 1 edit / 4 words = 0.25
    assert math.isclose(wer("the quick brown fox", "the quick brown cat"), 0.25)


def test_corpus_cer_aggregates_correctly() -> None:
    pairs = [
        ("abc", "abc"),       # 0 edits, 3 chars
        ("abcd", "abce"),     # 1 edit, 4 chars
        ("hello", "hallo"),   # 1 edit, 5 chars
    ]
    # total = 2 edits over 12 chars
    assert math.isclose(corpus_cer(pairs), 2 / 12)


def test_corpus_wer_aggregates_correctly() -> None:
    pairs = [
        ("a b c", "a b c"),       # 0 edits / 3 words
        ("a b c d", "a b x d"),   # 1 edit  / 4 words
    ]
    assert math.isclose(corpus_wer(pairs), 1 / 7)


@pytest.mark.parametrize(
    "ref,hyp,expected",
    [
        ("", "", 0.0),
        ("a", "", 1.0),
        ("ab", "cd", 1.0),  # every char replaced -> CER = 2/2 = 1.0
    ],
)
def test_cer_edge_cases(ref: str, hyp: str, expected: float) -> None:
    assert cer(ref, hyp) == expected
