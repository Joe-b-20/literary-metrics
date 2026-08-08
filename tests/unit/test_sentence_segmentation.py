"""Regression tests for sentence-boundary bugs in ``book_analyzer.text.segment``.

Covers: quote-terminal boundaries, pronoun/initial false positives, accented
capitals, and poetry mega-sentence fallback.
"""

from __future__ import annotations

import pytest
from book_analyzer.text.segment import split_sentences


def _texts(parts: list[tuple[int, int, str]]) -> list[str]:
    return [text for _, _, text in parts]


@pytest.mark.parametrize(
    "text",
    [
        'He said, "Stop." Then he left.',
        "He said, \u201cStop.\u201d Then he left.",
    ],
)
def test_quote_terminal_boundary_splits(text: str) -> None:
    parts = split_sentences(text)
    assert len(parts) == 2
    assert _texts(parts)[0].endswith(("Stop.\"", "Stop.\u201d"))
    assert _texts(parts)[1] == "Then he left."
    for start, end, chunk in parts:
        assert text[start:end] == chunk


def test_pronoun_i_and_bare_letter_split() -> None:
    text = "\u2026say I. All legs go to harvest soon."
    parts = split_sentences(text)
    assert len(parts) == 2
    assert _texts(parts)[0] == "\u2026say I."
    assert _texts(parts)[1] == "All legs go to harvest soon."
    for start, end, chunk in parts:
        assert text[start:end] == chunk


def test_accented_capital_starts_new_sentence() -> None:
    text = "Il partit. \u00c9tait-ce vrai?"
    parts = split_sentences(text)
    assert len(parts) == 2
    assert _texts(parts) == ["Il partit.", "\u00c9tait-ce vrai?"]


def test_known_abbreviations_do_not_split() -> None:
    text = "Mr. Smith left. Dr. Jones stayed."
    parts = split_sentences(text)
    assert len(parts) == 2
    assert _texts(parts) == ["Mr. Smith left.", "Dr. Jones stayed."]


def test_single_letter_initials_do_not_split() -> None:
    text = "A. B. Crowne arrived."
    parts = split_sentences(text)
    # Initials are conservatively kept together as one sentence.
    assert len(parts) == 1
    assert _texts(parts) == [text]


def test_time_abbreviations_do_not_split() -> None:
    text = "It was 3 p.m. The sun set."
    parts = split_sentences(text)
    assert len(parts) == 1
    assert _texts(parts) == [text]


def test_offsets_always_round_trip() -> None:
    text = (
        'He said, "Stop." Then he left. \u2026say I. All legs go to harvest soon. '
        "Il partit. \u00c9tait-ce vrai? Mr. Smith left. Dr. Jones stayed."
    )
    parts = split_sentences(text)
    assert len(parts) > 1
    for start, end, chunk in parts:
        assert text[start:end] == chunk


# ---------------------------------------------------------------------------
# Poetry mega-sentence fallback
# ---------------------------------------------------------------------------


def test_poetry_without_terminal_punctuation_splits_on_lines() -> None:
    poem = (
        "The woods are lovely, dark and deep\n"
        "But I have promises to keep\n"
        "And miles to go before I sleep"
    )
    parts = split_sentences(poem, is_poetry=True)
    assert len(parts) == 3
    assert _texts(parts) == [
        "The woods are lovely, dark and deep",
        "But I have promises to keep",
        "And miles to go before I sleep",
    ]
    for start, end, chunk in parts:
        assert poem[start:end] == chunk


def test_poetry_with_single_sentence_boundary_still_splits_on_lines() -> None:
    poem = "Whose woods these are I think I know.\nHis house is in the village though."
    parts = split_sentences(poem, is_poetry=True)
    assert len(parts) == 2
    assert _texts(parts) == [
        "Whose woods these are I think I know.",
        "His house is in the village though.",
    ]


def test_non_poetry_mega_sentence_stays_one_block() -> None:
    # Same shape as the poetry case, but is_poetry=False must NOT trigger the
    # line-splitting fallback for ordinary (non-verse) multi-line prose blocks.
    text = "The woods are lovely, dark and deep\nBut I have promises to keep"
    parts = split_sentences(text, is_poetry=False)
    assert len(parts) == 1
