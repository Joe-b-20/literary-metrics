"""Controlled construct-validity experiments on synthetic literary passages.

These tests check whether measurements move in the claimed direction when the
text is deliberately transformed — not merely whether values are finite.
"""

from __future__ import annotations

import pytest

from book_analyzer.analysis.dialogue import analyze_dialogue
from book_analyzer.analysis.lexical import analyze_lexical
from book_analyzer.analysis.mechanical import analyze_mechanical
from book_analyzer.analysis.pacing import analyze_pacing
from book_analyzer.analysis.sentiment import analyze_sentiment


def _units(texts: list[str], *, paragraph_ids: list[str] | None = None) -> list[dict]:
    return [
        {
            "sentence_id": f"s{i:03d}",
            "paragraph_id": (paragraph_ids[i] if paragraph_ids else f"p{i:03d}"),
            "chapter_id": "ch0",
            "text": text,
        }
        for i, text in enumerate(texts)
    ]


BASE = [
    "The old sailor watched the quiet harbor at dawn.",
    "Gulls circled above the wooden pier.",
    "A small boat drifted toward the open sea.",
    "Children laughed near the market stalls.",
    "Warm bread scented the morning air.",
]


def test_sentence_merge_increases_mean_length_preserves_word_mass() -> None:
    merged = [" ".join(BASE)]
    mech_a = analyze_mechanical(_units(BASE))
    mech_b = analyze_mechanical(_units(merged))
    mean_a = float(mech_a["sentence"]["n_words"].mean())
    mean_b = float(mech_b["sentence"]["n_words"].mean())
    words_a = int(mech_a["sentence"]["n_words"].sum())
    words_b = int(mech_b["sentence"]["n_words"].sum())
    assert mean_b > mean_a * 1.5
    assert abs(words_a - words_b) <= 2


def test_paragraph_redistribution_changes_paragraph_count_not_sentence_means() -> None:
    short_paras = [f"p{i}" for i in range(len(BASE))]
    long_paras = ["p0"] * len(BASE)
    mech_short = analyze_mechanical(_units(BASE, paragraph_ids=short_paras))
    mech_long = analyze_mechanical(_units(BASE, paragraph_ids=long_paras))
    sent_mean_s = float(mech_short["sentence"]["n_words"].mean())
    sent_mean_l = float(mech_long["sentence"]["n_words"].mean())
    assert abs(sent_mean_s - sent_mean_l) < 1e-9
    assert "paragraph" in mech_short and "paragraph" in mech_long
    assert len(mech_short["paragraph"]) > len(mech_long["paragraph"])


def test_dialogue_conversion_raises_dialogue_density() -> None:
    narr = BASE
    dial = [f'"{t}" he said.' if i % 2 == 0 else t for i, t in enumerate(BASE)]
    d_n = analyze_dialogue(_units(narr))
    d_d = analyze_dialogue(_units(dial))
    ratio_n = float(d_n["book"].iloc[0]["dialogue_word_proportion"])
    ratio_d = float(d_d["book"].iloc[0]["dialogue_word_proportion"])
    assert ratio_d > ratio_n + 0.05


def test_sentiment_polarity_flip_moves_compound() -> None:
    pos = [
        "The joyful celebration filled everyone with wonderful delight.",
        "Beautiful sunshine blessed the happy village.",
    ]
    neg = [
        "The terrible tragedy filled everyone with awful despair.",
        "Horrible darkness cursed the miserable village.",
    ]
    s_pos = analyze_sentiment(_units(pos), language="en", language_status="ok", language_confidence=0.99)
    s_neg = analyze_sentiment(_units(neg), language="en", language_status="ok", language_confidence=0.99)
    if (s_pos.get("meta") or {}).get("status") == "unavailable":
        pytest.skip("sentiment unavailable")
    mean_pos = float(s_pos["sentence"]["compound"].mean())
    mean_neg = float(s_neg["sentence"]["compound"].mean())
    assert mean_pos > 0.2
    assert mean_neg < -0.2


def test_punctuation_intensity_rises_without_token_explosion() -> None:
    plain = BASE
    punct = [t.replace(".", "?!...") for t in BASE]
    mech_a = analyze_mechanical(_units(plain))
    mech_b = analyze_mechanical(_units(punct))
    punct_a = float(mech_a["sentence"]["n_punct"].mean())
    punct_b = float(mech_b["sentence"]["n_punct"].mean())
    words_a = float(mech_a["sentence"]["n_words"].mean())
    words_b = float(mech_b["sentence"]["n_words"].mean())
    assert punct_b > punct_a
    assert abs(words_a - words_b) < 0.5


def test_lexical_repetition_lowers_ttr() -> None:
    diverse = [
        "Amber lanterns glowed beside the riverbank willows.",
        "Copper coins glittered under violet twilight clouds.",
        "Silent herons watched distant fishermen cast nets.",
    ]
    repetitive = [
        "The lanterns glowed beside the riverbank lanterns.",
        "The lanterns glowed under the riverbank lanterns.",
        "The lanterns glowed beside the riverbank lanterns.",
    ]
    lex_d = analyze_lexical(_units(diverse))
    lex_r = analyze_lexical(_units(repetitive))
    ttr_d = float(lex_d["diversity"].iloc[0]["ttr"])
    ttr_r = float(lex_r["diversity"].iloc[0]["ttr"])
    assert ttr_r < ttr_d


def test_pacing_responds_to_short_dialogue_burst() -> None:
    calm = [
        "In the long afternoon the archivist transcribed every margin note with patient care while the rain continued.",
        "Outside the courtyard remained empty except for a single sparrow hopping between wet stones.",
    ]
    burst = ['"Go!"', '"Now!"', '"Hurry!"', "She ran.", "Doors slammed."]
    dlg_calm = analyze_dialogue(_units(calm))["sentence"]
    dlg_burst = analyze_dialogue(_units(burst))["sentence"]
    p_calm = analyze_pacing(_units(calm), dialogue=dlg_calm)
    p_burst = analyze_pacing(_units(burst), dialogue=dlg_burst)
    mean_calm = float(p_calm["book"].iloc[0]["pacing_mean"])
    mean_burst = float(p_burst["book"].iloc[0]["pacing_mean"])
    assert mean_burst > mean_calm
