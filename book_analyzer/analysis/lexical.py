"""Lexical analysis: vocabulary, diversity, n-grams, collocations, keywords.

Frequency tables store *full* counts so stopwords can be included or excluded
without re-extraction.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.analysis._common import (
    normalize_units,
    safe_divide,
    tokenize_words,
)

logger = logging.getLogger(__name__)

# Minimal English stopword / function-word lists (measurement aids; not exhaustive).
STOPWORDS_EN = frozenset(
    """
    a an the and or but if then else when while for of to in on at by from with
    as into onto over under about against between through during before after
    above below up down out off again further once here there all both each few
    more most other some such no nor not only own same so than too very can will
    just don should now i me my myself we our ours ourselves you your yours
    yourself yourselves he him his himself she her hers herself it its itself
    they them their theirs themselves what which who whom this that these those
    am is are was were be been being have has had having do does did doing would
    could ought i'm you're he's she's it's we're they're i've you've we've
    they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll
    they'll isn't aren't wasn't weren't hasn't haven't hadn't doesn't don't
    didn't won't wouldn't shan't shouldn't can't cannot couldn't mustn't let's
    that's who's what's here's there's when's where's why's how's
    """.split()
)

FUNCTION_WORDS = frozenset(
    """
    the a an and or but if then else when while for of to in on at by from with
    as into onto over under about against between through during before after
    above below up down out off again further once
    """.split()
)

PRONOUNS = {
    "first": frozenset("i me my mine myself we us our ours ourselves".split()),
    "second": frozenset("you your yours yourself yourselves thou thee thy thine".split()),
    "third": frozenset(
        "he him his himself she her hers herself it its itself they them their "
        "theirs themselves one ones".split()
    ),
}

NEGATIONS = frozenset(
    "no not never neither nobody nothing nowhere none nor n't hardly scarcely barely".split()
)
INTENSIFIERS = frozenset(
    "very really extremely highly quite rather pretty so too absolutely utterly "
    "completely totally remarkably especially particularly incredibly".split()
)
MODALS = frozenset(
    "can could may might must shall should will would ought need dare".split()
)

LEMMA_LIGHT = {
    # Very light stemming-like map for common irregulars when spaCy unavailable
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "had": "have",
    "having": "have",
    "does": "do",
    "did": "do",
    "doing": "do",
    "gone": "go",
    "went": "go",
    "came": "come",
    "said": "say",
}


def analyze_lexical(
    sentences: Sequence[Any] | None = None,
    *,
    book_id: str | None = None,
    ngram_ns: Sequence[int] = (1, 2, 3),
    mattr_window: int = 50,
    mtld_threshold: float = 0.72,
    hdd_sample_size: int = 42,
    collocation_window: int = 4,
    min_collocation_count: int = 3,
    keyword_top_k: int = 50,
    reference_word_freqs: dict[str, float] | None = None,
    nlp: Any | None = None,
) -> dict[str, Any]:
    """Compute lexical profile with full frequency tables.

    Returns DataFrames that include an ``is_stopword`` flag so consumers can
    filter without re-running extraction.
    """
    units = normalize_units(sentences or [])
    if not units:
        return _empty(book_id)

    tokens_by_sent: list[list[str]] = []
    lemmas_by_sent: list[list[str]] = []
    chapter_tokens: dict[str, list[str]] = defaultdict(list)

    for u in units:
        try:
            words = [w.lower() for w in tokenize_words(u.text or "")]
            lemmas = _lemmatize(words, nlp=nlp, text=u.text or "")
            tokens_by_sent.append(words)
            lemmas_by_sent.append(lemmas)
            chap = u.chapter_id or "_unknown"
            chapter_tokens[chap].extend(words)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Lexical tokenization failed for %s: %s", u.sentence_id, exc)
            tokens_by_sent.append([])
            lemmas_by_sent.append([])

    all_tokens = [t for sent in tokens_by_sent for t in sent]
    all_lemmas = [t for sent in lemmas_by_sent for t in sent]
    n_tokens = len(all_tokens)
    types = set(all_tokens)
    vocab_size = len(types)

    word_counts = Counter(all_tokens)
    lemma_counts = Counter(all_lemmas)

    word_freq_df = _freq_frame(word_counts, n_tokens, kind="word")
    lemma_freq_df = _freq_frame(lemma_counts, len(all_lemmas), kind="lemma")

    hapax = [w for w, c in word_counts.items() if c == 1]
    hapax_df = pd.DataFrame(
        {"word": hapax, "count": 1, "is_stopword": [w in STOPWORDS_EN for w in hapax]}
    )

    diversity = {
        "vocab_size": vocab_size,
        "unique_word_count": vocab_size,
        "n_tokens": n_tokens,
        "ttr": safe_divide(vocab_size, n_tokens),
        "mattr": _mattr(all_tokens, window=mattr_window),
        "mtld": _mtld(all_tokens, threshold=mtld_threshold),
        "hdd": _hdd(all_tokens, sample_size=hdd_sample_size),
        "hapax_count": len(hapax),
        "hapax_ratio": safe_divide(len(hapax), vocab_size),
        "mattr_window": mattr_window,
        "mtld_threshold": mtld_threshold,
        "hdd_sample_size": hdd_sample_size,
        "kind": "measurement",
    }

    ngram_frames = {}
    for n in ngram_ns:
        ngram_frames[f"{n}gram"] = _ngram_frame(all_tokens, n)

    collocations_df = _collocations(
        all_tokens,
        window=collocation_window,
        min_count=min_collocation_count,
    )

    keywords_df = _keywords(word_counts, reference_word_freqs, top_k=keyword_top_k)

    function_df = _category_freq(word_counts, FUNCTION_WORDS, n_tokens, "function_word")
    pronoun_rows = []
    for person, vocab in PRONOUNS.items():
        c = sum(word_counts.get(w, 0) for w in vocab)
        pronoun_rows.append(
            {
                "person": person,
                "count": c,
                "per_1k_tokens": safe_divide(c, n_tokens) * 1000.0,
                "proportion": safe_divide(c, n_tokens),
            }
        )
    pronoun_df = pd.DataFrame(pronoun_rows)

    style_counts = {
        "negation": sum(word_counts.get(w, 0) for w in NEGATIONS),
        "intensifier": sum(word_counts.get(w, 0) for w in INTENSIFIERS),
        "modal": sum(word_counts.get(w, 0) for w in MODALS),
    }
    style_df = pd.DataFrame(
        [
            {
                "category": k,
                "count": v,
                "per_1k_tokens": safe_divide(v, n_tokens) * 1000.0,
                "proportion": safe_divide(v, n_tokens),
                "kind": "measurement",
            }
            for k, v in style_counts.items()
        ]
    )

    chapter_vocab_df = _chapter_vocabulary_change(chapter_tokens)
    if not word_freq_df.empty and "count" in word_freq_df.columns:
        repeated_words_df = word_freq_df[word_freq_df["count"] >= 2].copy()
    else:
        repeated_words_df = pd.DataFrame()

    rarity = None
    if reference_word_freqs:
        scores = []
        for w in all_tokens:
            # Higher rarity = lower reference frequency
            f = reference_word_freqs.get(w, 1e-8)
            scores.append(-math.log(max(f, 1e-12)))
        rarity = float(np.mean(scores)) if scores else None

    diversity["avg_word_rarity"] = rarity
    diversity["avg_word_rarity_note"] = (
        "Mean negative-log reference frequency when a reference corpus is supplied; "
        "None if unavailable."
        if reference_word_freqs
        else "Unavailable: no reference_word_freqs provided."
    )

    return {
        "diversity": pd.DataFrame([diversity]),
        "word_freq": word_freq_df,
        "lemma_freq": lemma_freq_df,
        "hapax": hapax_df,
        "ngrams": ngram_frames,
        "collocations": collocations_df,
        "keywords": keywords_df,
        "function_words": function_df,
        "pronouns": pronoun_df,
        "style_markers": style_df,
        "repeated_words": repeated_words_df,
        "chapter_vocabulary": chapter_vocab_df,
        "meta": {
            "kind": "measurement",
            "status": "ok",
            "book_id": book_id,
            "stopword_note": (
                "word_freq/lemma_freq/ngrams include is_stopword flags; "
                "filter without re-extraction."
            ),
            "lemmatizer": "spacy" if nlp is not None else "light_fallback",
        },
    }


def compute_lexical(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return analyze_lexical(*args, **kwargs)


def filter_frequencies(
    freq_df: pd.DataFrame,
    *,
    include_stopwords: bool = True,
    min_count: int = 1,
) -> pd.DataFrame:
    """Filter a stored frequency table without re-extraction."""
    if freq_df is None or freq_df.empty:
        return pd.DataFrame()
    df = freq_df.copy()
    if not include_stopwords and "is_stopword" in df.columns:
        df = df[~df["is_stopword"]]
    if "count" in df.columns:
        df = df[df["count"] >= min_count]
    return df.reset_index(drop=True)


def _empty(book_id: str | None) -> dict[str, Any]:
    return {
        "diversity": pd.DataFrame(),
        "word_freq": pd.DataFrame(),
        "lemma_freq": pd.DataFrame(),
        "hapax": pd.DataFrame(),
        "ngrams": {},
        "collocations": pd.DataFrame(),
        "keywords": pd.DataFrame(),
        "function_words": pd.DataFrame(),
        "pronouns": pd.DataFrame(),
        "style_markers": pd.DataFrame(),
        "repeated_words": pd.DataFrame(),
        "chapter_vocabulary": pd.DataFrame(),
        "meta": {"kind": "measurement", "status": "empty", "book_id": book_id},
    }


def _freq_frame(counts: Counter[str], n_tokens: int, kind: str) -> pd.DataFrame:
    columns = [kind, "count", "proportion", "per_1k_tokens", "is_stopword", "is_function_word", "kind"]
    if not counts:
        return pd.DataFrame(columns=columns)
    rows = []
    for w, c in counts.most_common():
        rows.append(
            {
                kind: w,
                "count": int(c),
                "proportion": safe_divide(c, n_tokens),
                "per_1k_tokens": safe_divide(c, n_tokens) * 1000.0,
                "is_stopword": w in STOPWORDS_EN,
                "is_function_word": w in FUNCTION_WORDS,
                "kind": "measurement",
            }
        )
    return pd.DataFrame(rows)


def _lemmatize(words: list[str], *, nlp: Any | None, text: str) -> list[str]:
    if nlp is not None and text:
        try:
            doc = nlp(text)
            return [t.lemma_.lower() for t in doc if not t.is_space]
        except Exception as exc:  # noqa: BLE001
            logger.warning("spaCy lemmatization failed, using fallback: %s", exc)
    out = []
    for w in words:
        if w in LEMMA_LIGHT:
            out.append(LEMMA_LIGHT[w])
        elif len(w) > 4 and w.endswith("ing"):
            out.append(w[:-3])
        elif len(w) > 3 and w.endswith("ed"):
            out.append(w[:-2])
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            out.append(w[:-1])
        else:
            out.append(w)
    return out


def _mattr(tokens: list[str], window: int = 50) -> float:
    if not tokens:
        return 0.0
    w = max(1, min(window, len(tokens)))
    if len(tokens) <= w:
        return safe_divide(len(set(tokens)), len(tokens))
    ratios = []
    for i in range(0, len(tokens) - w + 1):
        chunk = tokens[i : i + w]
        ratios.append(len(set(chunk)) / w)
    return float(np.mean(ratios)) if ratios else 0.0


def _mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis).

    Always returns an MTLD-scale value (tokens per factor), never a raw type
    count. Empty input → 0.0.
    """
    if not tokens:
        return 0.0

    def _mtld_one_way(seq: list[str]) -> float:
        factors = 0.0
        start = 0
        types: set[str] = set()
        for i, tok in enumerate(seq):
            types.add(tok)
            ttr = len(types) / (i - start + 1)
            if ttr <= threshold:
                factors += 1.0
                types = set()
                start = i + 1
        # Partial factor
        remainder = len(seq) - start
        if remainder > 0 and types:
            ttr = len(types) / remainder
            if ttr != 1.0:
                factors += (1.0 - ttr) / (1.0 - threshold)
        # If TTR never fell to the threshold, treat the whole span as one unit
        # of length len(seq) (standard finite MTLD for highly diverse short text).
        if factors < 1e-12:
            return float(len(seq))
        return len(seq) / factors

    forward = _mtld_one_way(tokens)
    backward = _mtld_one_way(list(reversed(tokens)))
    return float((forward + backward) / 2.0)


def _hdd(tokens: list[str], sample_size: int = 42) -> float:
    """HD-D approximation via hypergeometric expected TTR for sample_size."""
    n = len(tokens)
    if n == 0:
        return 0.0
    sample_size = min(sample_size, n)
    counts = Counter(tokens)
    # Expected number of types in a random sample of size sample_size
    expected = 0.0
    for c in counts.values():
        # P(type appears at least once) = 1 - C(n-c, k)/C(n, k)
        if n - c < sample_size:
            p = 1.0
        else:
            p = 1.0 - _hypergeom_miss_prob(n, c, sample_size)
        expected += p
    return float(expected / sample_size)


def _hypergeom_miss_prob(n: int, freq: int, k: int) -> float:
    """Probability a type with `freq` occurrences is missing from sample of k."""
    # Product form to avoid huge factorials: C(n-freq, k)/C(n,k)
    if k == 0:
        return 1.0
    if n - freq < k:
        return 0.0
    p = 1.0
    for i in range(k):
        p *= (n - freq - i) / (n - i)
    return float(p)


def _ngram_frame(tokens: list[str], n: int) -> pd.DataFrame:
    if n < 1 or len(tokens) < n:
        return pd.DataFrame()
    grams = Counter(
        tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
    )
    total = sum(grams.values())
    rows = []
    for g, c in grams.most_common():
        is_stop = all(t in STOPWORDS_EN for t in g)
        rows.append(
            {
                "ngram": " ".join(g),
                "n": n,
                "count": int(c),
                "proportion": safe_divide(c, total),
                "is_stopword_only": is_stop,
                "is_stopword": is_stop,  # alias for filter_frequencies
                "kind": "measurement",
            }
        )
    return pd.DataFrame(rows)


def _collocations(
    tokens: list[str],
    window: int = 4,
    min_count: int = 3,
) -> pd.DataFrame:
    """Pointwise mutual information collocations within a sliding window."""
    if len(tokens) < 2:
        return pd.DataFrame()
    unigrams = Counter(tokens)
    pair_counts: Counter[tuple[str, str]] = Counter()
    n = len(tokens)
    for i, w1 in enumerate(tokens):
        for j in range(i + 1, min(i + window + 1, n)):
            w2 = tokens[j]
            if w1 == w2:
                continue
            pair = tuple(sorted((w1, w2)))
            pair_counts[pair] += 1

    rows = []
    for (a, b), c in pair_counts.items():
        if c < min_count:
            continue
        # Skip stopword-only pairs by default flag; still store them
        p_ab = safe_divide(c, n)
        p_a = safe_divide(unigrams[a], n)
        p_b = safe_divide(unigrams[b], n)
        if p_a <= 0.0 or p_b <= 0.0 or p_ab <= 0.0:
            continue
        pmi = math.log2(p_ab / (p_a * p_b))
        rows.append(
            {
                "word_a": a,
                "word_b": b,
                "count": int(c),
                "pmi": float(pmi),
                "is_stopword": a in STOPWORDS_EN and b in STOPWORDS_EN,
                "kind": "measurement",
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("pmi", ascending=False).reset_index(drop=True)


def _keywords(
    word_counts: Counter[str],
    reference: dict[str, float] | None,
    top_k: int = 50,
) -> pd.DataFrame:
    """Simple log-odds / relative frequency keywords."""
    total = sum(word_counts.values()) or 1
    rows = []
    for w, c in word_counts.items():
        if w in STOPWORDS_EN or len(w) < 3:
            continue
        p = c / total
        if reference and w in reference:
            score = math.log2(max(p, 1e-12) / max(reference[w], 1e-12))
            method = "log_ratio_vs_reference"
        else:
            # Within-book prominence: frequency * rarity of length-normalized mass
            score = c * math.log2(1 + c) / math.log2(2 + total)
            method = "within_book_prominence"
        rows.append(
            {
                "word": w,
                "count": int(c),
                "score": float(score),
                "method": method,
                "is_stopword": False,
                "kind": "measurement",
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("score", ascending=False).head(top_k).reset_index(drop=True)


def _category_freq(
    word_counts: Counter[str],
    vocab: frozenset[str],
    n_tokens: int,
    label: str,
) -> pd.DataFrame:
    rows = []
    for w in sorted(vocab):
        c = word_counts.get(w, 0)
        if c == 0:
            continue
        rows.append(
            {
                label: w,
                "count": int(c),
                "proportion": safe_divide(c, n_tokens),
                "per_1k_tokens": safe_divide(c, n_tokens) * 1000.0,
                "is_stopword": True,
                "kind": "measurement",
            }
        )
    return pd.DataFrame(rows)


def _chapter_vocabulary_change(
    chapter_tokens: dict[str, list[str]],
) -> pd.DataFrame:
    chapters = list(chapter_tokens.keys())
    rows = []
    prev_types: set[str] | None = None
    cumulative: set[str] = set()
    for chap in chapters:
        toks = chapter_tokens[chap]
        types = set(toks)
        new_vs_prev = len(types - prev_types) if prev_types is not None else len(types)
        new_vs_cum = len(types - cumulative)
        overlap_prev = (
            safe_divide(len(types & prev_types), len(types | prev_types))
            if prev_types is not None
            else 1.0
        )
        rows.append(
            {
                "chapter_id": chap,
                "n_tokens": len(toks),
                "vocab_size": len(types),
                "ttr": safe_divide(len(types), len(toks)),
                "new_types_vs_prev_chapter": new_vs_prev,
                "new_types_vs_cumulative": new_vs_cum,
                "jaccard_vs_prev_chapter": overlap_prev,
                "cumulative_vocab": len(cumulative | types),
                "kind": "measurement",
            }
        )
        cumulative |= types
        prev_types = types
    return pd.DataFrame(rows)
