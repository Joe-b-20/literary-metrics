"""Part-of-speech and syntactic complexity analysis via spaCy.

Parser output is treated as fallible measurement. Parser/model versions are
recorded. Long or malformed sentences are skipped with warnings rather than
crashing the pipeline.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import normalize_units
from book_analyzer.analysis._provenance import package_versions

logger = logging.getLogger(__name__)

# Universal POS coarse buckets
OPEN_CLASS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}
CLAUSE_DEPS = {"ccomp", "xcomp", "advcl", "acl", "relcl"}
COORD_DEPS = {"conj", "cc"}
SUBORD_DEPS = {"mark", "advcl", "ccomp", "acl", "relcl"}
PASSIVE_DEPS = {"nsubjpass", "auxpass", "csubjpass"}  # spaCy v2 names; v3 uses Voice morph
TENSE_MAP = {
    "Past": "past",
    "Pres": "present",
    "Fut": "future",
}

DEFAULT_MAX_LENGTH = 1_000_000


def analyze_pos_syntax(
    sentences: Sequence[Any] | None = None,
    *,
    nlp: Any | None = None,
    model_name: str = "en_core_web_sm",
    book_id: str | None = None,
    max_sentence_chars: int = 5000,
) -> dict[str, Any]:
    """Run POS tagging and syntactic complexity measurements.

    Parameters
    ----------
    nlp :
        Optional pre-loaded spaCy Language. If None, attempts to load ``model_name``.
    max_sentence_chars :
        Sentences longer than this are truncated for parsing (original length recorded).
    """
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id, reason="No sentences provided.", status="empty")

    nlp_obj, version_info, err = _ensure_nlp(nlp, model_name)
    if nlp_obj is None:
        return _empty(book_id, reason=err or "spaCy model unavailable.", status="unavailable")

    sent_rows: list[dict[str, Any]] = []
    pos_counter: Counter[str] = Counter()
    tag_counter: Counter[str] = Counter()
    dep_counter: Counter[str] = Counter()

    for u in units:
        try:
            row, pos_c, tag_c, dep_c = _analyze_sentence(
                u, nlp_obj, max_sentence_chars=max_sentence_chars
            )
            sent_rows.append(row)
            pos_counter.update(pos_c)
            tag_counter.update(tag_c)
            dep_counter.update(dep_c)
        except Exception as exc:  # noqa: BLE001
            logger.warning("POS/syntax failed for %s: %s", u.sentence_id, exc)
            sent_rows.append(
                {
                    "sentence_id": u.sentence_id,
                    "paragraph_id": u.paragraph_id,
                    "chapter_id": u.chapter_id,
                    "position": u.position,
                    "parse_ok": False,
                    "error": str(exc),
                    "kind": "measurement",
                }
            )

    sent_df = pd.DataFrame(sent_rows)
    if "parse_ok" in sent_df.columns:
        ok = sent_df[sent_df["parse_ok"] == True]  # noqa: E712
    else:
        ok = sent_df

    chapter_df = _aggregate(ok, "chapter_id") if not ok.empty else pd.DataFrame()
    book_df = _book_summary(ok, pos_counter, tag_counter, dep_counter, book_id)

    pos_dist = _count_frame(pos_counter, "pos")
    tag_dist = _count_frame(tag_counter, "tag")
    dep_dist = _count_frame(dep_counter, "dep")

    status = "ok"
    if ok.empty and not sent_df.empty:
        status = "ok_with_failures"
    elif sent_df.empty:
        status = "empty"

    return {
        "sentence": sent_df,
        "chapter": chapter_df,
        "book": book_df,
        "pos_distribution": pos_dist,
        "tag_distribution": tag_dist,
        "dep_distribution": dep_dist,
        "meta": {
            "kind": "measurement",
            "status": status,
            "book_id": book_id,
            "parser": version_info,
            "model_name": version_info.get("model_name", model_name),
            "model_revision": version_info.get("model_version"),
            "device": "cpu",
            "package_versions": package_versions(["spacy"]),
            "max_sentence_chars": max_sentence_chars,
            "limitation": (
                "Parser labels are model-dependent and may be incorrect for "
                "literary, archaic, or malformed prose."
            ),
        },
    }


def compute_pos_syntax(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_pos_syntax(*args, **kwargs)


def _ensure_nlp(nlp: Any | None, model_name: str) -> tuple[Any | None, dict[str, Any], str | None]:
    try:
        import spacy
    except ImportError:
        return None, {}, "spaCy is not installed."

    version_info = {
        "spacy_version": getattr(spacy, "__version__", "unknown"),
        "model_name": model_name,
        "model_version": None,
    }
    if nlp is not None:
        if hasattr(nlp, "meta"):
            version_info["model_name"] = nlp.meta.get("name", model_name)
            version_info["model_version"] = nlp.meta.get("version")
            version_info["lang"] = nlp.meta.get("lang")
        # Raise max length for long sentences
        if hasattr(nlp, "max_length"):
            nlp.max_length = max(getattr(nlp, "max_length", 0), DEFAULT_MAX_LENGTH)
        return nlp, version_info, None

    try:
        nlp_obj = spacy.load(model_name)
    except Exception as exc:  # noqa: BLE001
        # Try blank English with sentencizer only — insufficient for full analysis
        logger.warning("Could not load spaCy model %s: %s", model_name, exc)
        return None, version_info, f"Could not load spaCy model '{model_name}': {exc}"

    if hasattr(nlp_obj, "meta"):
        version_info["model_name"] = nlp_obj.meta.get("name", model_name)
        version_info["model_version"] = nlp_obj.meta.get("version")
        version_info["lang"] = nlp_obj.meta.get("lang")
    if hasattr(nlp_obj, "max_length"):
        nlp_obj.max_length = max(getattr(nlp_obj, "max_length", 0), DEFAULT_MAX_LENGTH)
    return nlp_obj, version_info, None


def _analyze_sentence(
    u: Any,
    nlp: Any,
    *,
    max_sentence_chars: int,
) -> tuple[dict[str, Any], Counter[str], Counter[str], Counter[str]]:
    text = u.text or ""
    original_len = len(text)
    truncated = False
    if original_len > max_sentence_chars:
        text = text[:max_sentence_chars]
        truncated = True
        logger.warning(
            "Truncated sentence %s from %s to %s chars for parsing",
            u.sentence_id,
            original_len,
            max_sentence_chars,
        )

    if not text.strip():
        empty_pos: Counter[str] = Counter()
        row = {
            "sentence_id": u.sentence_id,
            "paragraph_id": u.paragraph_id,
            "chapter_id": u.chapter_id,
            "position": u.position,
            "parse_ok": True,
            "n_tokens": 0,
            "original_n_chars": original_len,
            "truncated_for_parse": truncated,
            "noun_density": 0.0,
            "verb_density": 0.0,
            "adj_density": 0.0,
            "adv_density": 0.0,
            "pronoun_count": 0,
            "conjunction_count": 0,
            "aux_count": 0,
            "determiner_count": 0,
            "interjection_count": 0,
            "punct_count": 0,
            "tense": "unknown",
            "voice": "unknown",
            "coordination_count": 0,
            "subordination_count": 0,
            "coordination_density": 0.0,
            "subordination_density": 0.0,
            "is_fragment": True,
            "dep_tree_depth_mean": 0.0,
            "dep_tree_depth_max": 0,
            "dep_distance_mean": 0.0,
            "dep_distance_max": 0.0,
            "clause_count": 0,
            "subordinate_clause_count": 0,
            "clause_density": 0.0,
            "phrase_length_mean": 0.0,
            "phrase_length_max": 0,
            "nesting_score": 0.0,
            "kind": "measurement",
        }
        return row, empty_pos, Counter(), Counter()

    doc = nlp(text)
    tokens = [t for t in doc if not t.is_space]
    pos_c: Counter[str] = Counter(t.pos_ for t in tokens)
    tag_c: Counter[str] = Counter(t.tag_ for t in tokens)
    dep_c: Counter[str] = Counter(t.dep_ for t in tokens)

    n_tokens = len(tokens) or 1
    noun_d = (pos_c.get("NOUN", 0) + pos_c.get("PROPN", 0)) / n_tokens
    verb_d = pos_c.get("VERB", 0) / n_tokens
    adj_d = pos_c.get("ADJ", 0) / n_tokens
    adv_d = pos_c.get("ADV", 0) / n_tokens

    tense = _detect_tense(tokens)
    voice = _detect_voice(doc, tokens)
    coord = sum(dep_c.get(d, 0) for d in COORD_DEPS)
    subord = sum(dep_c.get(d, 0) for d in SUBORD_DEPS)
    is_fragment = _is_fragment(doc, tokens)

    depths = [_token_depth(t) for t in tokens]
    dep_dists = [_dep_distance(t) for t in tokens if t.head is not t]
    clause_count = 1 + sum(1 for t in tokens if t.dep_ in CLAUSE_DEPS)
    phrase_lens = _phrase_lengths(doc)

    row = {
        "sentence_id": u.sentence_id,
        "paragraph_id": u.paragraph_id,
        "chapter_id": u.chapter_id,
        "position": u.position,
        "parse_ok": True,
        "n_tokens": len(tokens),
        "original_n_chars": original_len,
        "truncated_for_parse": truncated,
        "noun_density": noun_d,
        "verb_density": verb_d,
        "adj_density": adj_d,
        "adv_density": adv_d,
        "pronoun_count": pos_c.get("PRON", 0),
        "conjunction_count": pos_c.get("CCONJ", 0) + pos_c.get("SCONJ", 0),
        "aux_count": pos_c.get("AUX", 0),
        "determiner_count": pos_c.get("DET", 0),
        "interjection_count": pos_c.get("INTJ", 0),
        "punct_count": pos_c.get("PUNCT", 0),
        "tense": tense,
        "voice": voice,
        "coordination_count": coord,
        "subordination_count": subord,
        "coordination_density": coord / n_tokens,
        "subordination_density": subord / n_tokens,
        "is_fragment": is_fragment,
        "dep_tree_depth_mean": float(np.mean(depths)) if depths else 0.0,
        "dep_tree_depth_max": int(max(depths)) if depths else 0,
        "dep_distance_mean": float(np.mean(dep_dists)) if dep_dists else 0.0,
        "dep_distance_max": float(max(dep_dists)) if dep_dists else 0.0,
        "clause_count": clause_count,
        "subordinate_clause_count": sum(1 for t in tokens if t.dep_ in CLAUSE_DEPS),
        "clause_density": clause_count / max(len(tokens), 1),
        "phrase_length_mean": float(np.mean(phrase_lens)) if phrase_lens else 0.0,
        "phrase_length_max": int(max(phrase_lens)) if phrase_lens else 0,
        "nesting_score": float(np.mean(depths)) * (clause_count / max(len(tokens), 1)) if depths else 0.0,
        "kind": "measurement",
    }
    # POS count columns for sentence-level storage
    for pos, c in pos_c.items():
        row[f"pos_{pos}"] = int(c)
    return row, pos_c, tag_c, dep_c


def _token_depth(token: Any) -> int:
    """Depth from *token* to the dependency-tree root.

    spaCy ``Token`` objects are thin C-level proxies: ``token.head is token`` is
    unreliable even for ROOT (each access returns a fresh proxy). Always compare
    token indices (``.i``), never Python object identity / ``id()``.
    """
    depth = 0
    seen: set[int] = set()
    cur = token
    while cur.head.i != cur.i and cur.i not in seen:
        seen.add(cur.i)
        cur = cur.head
        depth += 1
        if depth > 200:
            break
    return depth


def _dep_distance(token: Any) -> int:
    return abs(token.i - token.head.i)


def _detect_tense(tokens: Sequence[Any]) -> str:
    votes: Counter[str] = Counter()
    for t in tokens:
        morph = getattr(t, "morph", None)
        if morph is None:
            continue
        tense = morph.get("Tense")
        if tense:
            for val in tense:
                votes[TENSE_MAP.get(val, val.lower())] += 1
        # Fallback on tags
        tag = getattr(t, "tag_", "")
        if tag in {"VBD", "VBN"}:
            votes["past"] += 1
        elif tag in {"VBP", "VBZ", "VBG"}:
            votes["present"] += 1
        elif tag == "MD" and t.lemma_.lower() in {"will", "shall"}:
            votes["future"] += 1
    if not votes:
        return "unknown"
    return votes.most_common(1)[0][0]


def _detect_voice(doc: Any, tokens: Sequence[Any]) -> str:
    # spaCy v3: check morph Voice=Pass or passive dependency patterns
    for t in tokens:
        morph = getattr(t, "morph", None)
        if morph is not None:
            voice = morph.get("Voice")
            if voice and any(v.lower().startswith("pass") for v in voice):
                return "passive"
        if t.dep_ in PASSIVE_DEPS or t.dep_ == "auxpass":
            return "passive"
        # Common English passive: aux "be" + VBN with nsubj
    # Heuristic: be-aux + past participle
    for t in tokens:
        if t.tag_ == "VBN":
            for child in t.children:
                if child.lemma_ == "be" and child.pos_ == "AUX":
                    return "passive"
            if t.head.lemma_ == "be" and t.head.pos_ == "AUX":
                return "passive"
    return "active" if tokens else "unknown"


def _is_fragment(doc: Any, tokens: Sequence[Any]) -> bool:
    if not tokens:
        return True
    has_verb = any(t.pos_ in {"VERB", "AUX"} for t in tokens)
    has_subject = any(t.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"} for t in tokens)
    # Short verbless units are often fragments/headings
    if len(tokens) <= 3 and not has_verb:
        return True
    if has_verb and not has_subject and len(tokens) <= 8:
        return True
    return False


def _phrase_lengths(doc: Any) -> list[int]:
    lengths: list[int] = []
    try:
        for chunk in doc.noun_chunks:
            lengths.append(len(chunk))
    except Exception:  # noqa: BLE001
        pass
    return lengths


def _aggregate(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if col not in df.columns or df.empty:
        return pd.DataFrame()
    numeric = [
        c
        for c in df.columns
        if c
        not in {
            "sentence_id",
            "paragraph_id",
            "chapter_id",
            "tense",
            "voice",
            "kind",
            "error",
            "parse_ok",
            "truncated_for_parse",
        }
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    g = df.groupby(col, dropna=False)
    out = g[numeric].mean().reset_index()
    out["n_sentences"] = g.size().values
    out["fragment_rate"] = g["is_fragment"].mean().values if "is_fragment" in df else np.nan
    out["passive_rate"] = (
        g["voice"].apply(lambda s: float((s == "passive").mean())).values
        if "voice" in df
        else np.nan
    )
    out["kind"] = "measurement"
    return out


def _book_summary(
    df: pd.DataFrame,
    pos_c: Counter[str],
    tag_c: Counter[str],
    dep_c: Counter[str],
    book_id: str | None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame([{"book_id": book_id, "status": "empty"}])
    total_pos = sum(pos_c.values()) or 1
    row = {
        "book_id": book_id,
        "n_sentences_parsed": int(len(df)),
        "noun_density_mean": float(df["noun_density"].mean()) if "noun_density" in df else 0.0,
        "verb_density_mean": float(df["verb_density"].mean()) if "verb_density" in df else 0.0,
        "adj_density_mean": float(df["adj_density"].mean()) if "adj_density" in df else 0.0,
        "adv_density_mean": float(df["adv_density"].mean()) if "adv_density" in df else 0.0,
        "dep_tree_depth_mean": float(df["dep_tree_depth_mean"].mean())
        if "dep_tree_depth_mean" in df
        else 0.0,
        "dep_tree_depth_max": int(df["dep_tree_depth_max"].max())
        if "dep_tree_depth_max" in df
        else 0,
        "dep_distance_mean": float(df["dep_distance_mean"].mean())
        if "dep_distance_mean" in df
        else 0.0,
        "clause_count_mean": float(df["clause_count"].mean()) if "clause_count" in df else 0.0,
        "clause_density_mean": float(df["clause_density"].mean())
        if "clause_density" in df
        else 0.0,
        "fragment_rate": float(df["is_fragment"].mean()) if "is_fragment" in df else 0.0,
        "passive_rate": float((df["voice"] == "passive").mean()) if "voice" in df else 0.0,
        "coordination_density_mean": float(df["coordination_density"].mean())
        if "coordination_density" in df
        else 0.0,
        "subordination_density_mean": float(df["subordination_density"].mean())
        if "subordination_density" in df
        else 0.0,
        "pos_entropy": _entropy_from_counter(pos_c),
        "kind": "measurement",
    }
    for pos, c in pos_c.items():
        row[f"pos_{pos}_prop"] = c / total_pos
    return pd.DataFrame([row])


def _entropy_from_counter(counter: Counter[str]) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counter.values():
        p = c / total
        if p > 0:
            ent -= p * np.log2(p)
    return float(ent)


def _count_frame(counter: Counter[str], label: str) -> pd.DataFrame:
    total = sum(counter.values()) or 1
    return pd.DataFrame(
        [
            {
                label: k,
                "count": int(v),
                "proportion": v / total,
                "kind": "measurement",
            }
            for k, v in counter.most_common()
        ]
    )


def _empty(book_id: str | None, reason: str, *, status: str = "unavailable") -> dict[str, Any]:
    return {
        "sentence": pd.DataFrame(),
        "chapter": pd.DataFrame(),
        "book": pd.DataFrame(),
        "pos_distribution": pd.DataFrame(),
        "tag_distribution": pd.DataFrame(),
        "dep_distribution": pd.DataFrame(),
        "meta": {
            "kind": "measurement",
            "status": status,
            "book_id": book_id,
            "reason": reason,
        },
    }
