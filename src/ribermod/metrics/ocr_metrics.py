"""OCR evaluation metrics: Character Error Rate (CER) and Word Error Rate (WER).

Both metrics are defined via edit distance (Levenshtein). For a reference
string ``r`` and a hypothesis string ``h``::

    CER = edit_distance_chars(r, h) / len_chars(r)
    WER = edit_distance_words(r, h) / len_words(r)

The functions below implement a pure-Python Levenshtein distance so that
the core metrics are available without optional dependencies. When the
``[metrics]`` extra is installed, :func:`wer` and :func:`cer` can be
delegated to the ``jiwer`` implementation for performance on large corpora,
but the defaults here are correct and fast enough for SROIE-scale datasets.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def _levenshtein(ref: Sequence, hyp: Sequence) -> int:
    """Compute Levenshtein edit distance between two sequences.

    Works with any sequence type (string, tuple of tokens, list of words).
    Runs in O(n*m) time and O(min(n, m)) space.
    """
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref

    if not hyp:
        return len(ref)

    previous_row = list(range(len(hyp) + 1))
    for i, r_item in enumerate(ref, start=1):
        current_row = [i] + [0] * len(hyp)
        for j, h_item in enumerate(hyp, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            replace_cost = previous_row[j - 1] + (0 if r_item == h_item else 1)
            current_row[j] = min(insert_cost, delete_cost, replace_cost)
        previous_row = current_row

    return previous_row[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate for a single pair.

    Returns 0.0 if both strings are empty. Returns 1.0 for any non-empty
    hypothesis when the reference is empty (everything is an insertion).
    """
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _levenshtein(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate for a single pair.

    Splits both strings on whitespace. Returns 0.0 if the reference has no
    words and neither does the hypothesis; 1.0 if only the hypothesis has
    words.
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(tuple(ref_words), tuple(hyp_words)) / len(ref_words)


def corpus_cer(pairs: Iterable[tuple[str, str]]) -> float:
    """CER aggregated over a corpus.

    Uses the standard definition: total edits across all pairs divided by
    total reference length. This is preferable to averaging per-document
    CER when documents have very different lengths.
    """
    total_edits = 0
    total_chars = 0
    for ref, hyp in pairs:
        total_edits += _levenshtein(ref, hyp)
        total_chars += len(ref)
    if total_chars == 0:
        return 0.0
    return total_edits / total_chars


def corpus_wer(pairs: Iterable[tuple[str, str]]) -> float:
    """WER aggregated over a corpus, with the same definition as corpus CER."""
    total_edits = 0
    total_words = 0
    for ref, hyp in pairs:
        ref_words = tuple(ref.split())
        hyp_words = tuple(hyp.split())
        total_edits += _levenshtein(ref_words, hyp_words)
        total_words += len(ref_words)
    if total_words == 0:
        return 0.0
    return total_edits / total_words
