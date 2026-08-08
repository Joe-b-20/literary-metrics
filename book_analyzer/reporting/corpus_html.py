"""Corpus-level HTML report."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from book_analyzer.reporting._util import (
    TEMPLATE_DIR,
    as_dataframe,
    as_records,
    ensure_dir,
    first_present,
    safe_float,
    stringify_metadata,
    write_json,
)
from book_analyzer.reporting.figures import (
    COLORS,
    LAYOUT_BASE,
    _ensure_local_plotly,
    _render_figure_html,
)


def _as_title(value: Any) -> str:
    return stringify_metadata(value, default="Untitled")


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


RESEMBLANCE_LABELS = {
    "semantic": "Similar wording / meaning patterns",
    "stylistic": "Similar writing style",
    "topic": "Shared topics",
    "emotional_arc": "Similar emotional shape over the book",
    "pacing": "Similar pacing",
    "lexical": "Similar vocabulary profile",
    "composite": "Overall resemblance (average of the measures above)",
}


def _fmt_int(value: Any) -> str:
    num = safe_float(value)
    if num is None:
        return "—"
    try:
        return f"{int(num):,}"
    except (TypeError, ValueError, OverflowError):
        return "—"


def _as_count(value: Any) -> int | None:
    """Coerce word/chapter counts that may be MetadataValue dicts."""
    num = safe_float(value)
    if num is None:
        return None
    try:
        return int(num)
    except (TypeError, ValueError, OverflowError):
        return None


def _fmt_pct(value: Any) -> str:
    num = safe_float(value)
    if num is None:
        return "—"
    try:
        return f"{num * 100:.0f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_score(value: Any) -> str:
    num = safe_float(value)
    if num is None:
        return "—"
    try:
        return f"{num:.2f}"
    except (TypeError, ValueError):
        return "—"


def build_corpus_report_context(
    corpus: Mapping[str, Any] | None = None,
    *,
    books: Sequence[Mapping[str, Any]] | None = None,
    comparisons: Any = None,
    fingerprints: Any = None,
    clusters: Sequence[Mapping[str, Any]] | None = None,
    outliers: Sequence[Mapping[str, Any]] | None = None,
    nearest_neighbors: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    patterns: Sequence[Any] | None = None,
    book_report_href_template: str = "../books/{book_id}/report/index.html",
) -> dict[str, Any]:
    """Assemble Jinja context for the corpus report."""
    corpus = dict(corpus or {})
    book_rows = list(books or corpus.get("books") or [])
    if not book_rows and "book_index" in corpus:
        book_rows = as_records(corpus["book_index"])

    # Normalize book cards
    normalized = []
    title_by_id: dict[str, str] = {}
    for row in book_rows:
        if not isinstance(row, Mapping):
            continue
        book_id = str(row.get("book_id") or row.get("id") or "unknown")
        title = _as_title(row.get("title")) if row.get("title") is not None else book_id
        title_by_id[book_id] = title
        n_words = _as_count(row.get("n_words") if row.get("n_words") is not None else row.get("word_count"))
        n_chapters = _as_count(
            row.get("n_chapters") if row.get("n_chapters") is not None else row.get("chapter_count")
        )
        author = stringify_metadata(
            first_present(row, ("author", "authors", "creator", "creators"), default=None),
            default="Unknown",
        )
        normalized.append(
            {
                "book_id": book_id,
                "title": title,
                "author": author,
                "status": row.get("status") or row.get("processing_status") or "unknown",
                "extraction_status": row.get("extraction_status") or row.get("quality_status") or "n/a",
                "n_words": n_words,
                "n_words_display": _fmt_int(n_words),
                "n_chapters": n_chapters,
                "n_chapters_display": _fmt_int(n_chapters) if n_chapters is not None else "—",
                "language": stringify_metadata(row.get("language") or row.get("detected_language"), default=None),
                "href": book_report_href_template.format(book_id=book_id),
                "quality_href": f"../books/{book_id}/quality/extraction_report.html",
                "tags": list(row.get("tags") or [])
                + (["likely_duplicate"] if row.get("duplicate_of") else []),
                "duplicate_of": row.get("duplicate_of"),
                "search_blob": " ".join(
                    str(x)
                    for x in (
                        book_id,
                        title,
                        author,
                        row.get("status"),
                        row.get("language"),
                        row.get("duplicate_of"),
                    )
                    if x
                ).lower(),
            }
        )

    comparisons_df = as_dataframe(comparisons if comparisons is not None else corpus.get("comparisons"))
    fingerprints_df = as_dataframe(fingerprints if fingerprints is not None else corpus.get("fingerprints"))
    clusters_raw = as_records(clusters if clusters is not None else corpus.get("clusters"))
    outliers_raw = as_records(outliers if outliers is not None else corpus.get("outliers"))
    nn_raw = nearest_neighbors if nearest_neighbors is not None else corpus.get("nearest_neighbors")

    # Nearest neighbors → readable cards grouped by book title
    neighbor_cards: list[dict[str, Any]] = []
    if isinstance(nn_raw, dict):
        grouped_rows = []
        for book, neighbors in nn_raw.items():
            for nb in as_records(neighbors):
                row = dict(nb)
                row.setdefault("book_id", book)
                grouped_rows.append(row)
        nn_rows = grouped_rows
    else:
        nn_rows = as_records(nn_raw)

    by_book: dict[str, list[dict[str, Any]]] = {}
    for row in nn_rows:
        book = str(row.get("book_id") or "")
        neighbor = str(row.get("neighbor_book_id") or row.get("neighbor_id") or row.get("neighbor") or "")
        if not book or not neighbor:
            continue
        score = row.get("composite_similarity") or row.get("score") or row.get("similarity")
        by_book.setdefault(book, []).append(
            {
                "neighbor_book_id": neighbor,
                "neighbor_title": title_by_id.get(neighbor, neighbor),
                "neighbor_href": book_report_href_template.format(book_id=neighbor),
                "score": score,
                "score_display": _fmt_score(score),
                "score_pct": _fmt_pct(score),
                "rank": row.get("rank"),
                "kind": RESEMBLANCE_LABELS.get(
                    str(row.get("resemblance_type") or "composite"),
                    str(row.get("resemblance_type") or "overall resemblance"),
                ),
                "explanation": row.get("explanation")
                or "Closest book by the overall resemblance score (not a claim that the books tell the same story).",
            }
        )
    for book_id, neighbors in by_book.items():
        neighbors = sorted(neighbors, key=lambda n: (n.get("rank") is None, n.get("rank") or 0, -(n.get("score") or 0)))
        neighbor_cards.append(
            {
                "book_id": book_id,
                "title": title_by_id.get(book_id, book_id),
                "href": book_report_href_template.format(book_id=book_id),
                "neighbors": neighbors[:5],
            }
        )
    neighbor_cards.sort(key=lambda c: c["title"].casefold())

    # Clusters → group members under plain labels
    cluster_groups: dict[str, list[str]] = {}
    for row in clusters_raw:
        if not isinstance(row, Mapping):
            continue
        if "members" in row or "books" in row:
            cid = str(row.get("cluster_id") or row.get("id") or row.get("label") or "group")
            for m in row.get("members") or row.get("books") or []:
                mid = m.get("book_id") if isinstance(m, Mapping) else m
                if mid:
                    cluster_groups.setdefault(cid, []).append(str(mid))
        else:
            cid = str(row.get("cluster") or row.get("cluster_id") or "group")
            bid = row.get("book_id")
            if bid:
                cluster_groups.setdefault(cid, []).append(str(bid))
    cluster_cards = []
    for i, (cid, members) in enumerate(sorted(cluster_groups.items(), key=lambda kv: str(kv[0])), start=1):
        member_cards = [
            {
                "book_id": mid,
                "title": title_by_id.get(mid, mid),
                "href": book_report_href_template.format(book_id=mid),
            }
            for mid in members
        ]
        member_cards.sort(key=lambda m: m["title"].casefold())
        cluster_cards.append(
            {
                "label": f"Group {i}",
                "cluster_id": cid,
                "n_members": len(member_cards),
                "members": member_cards,
                "summary": f"{len(member_cards)} books that measured as stylistically/semantically close to each other.",
            }
        )

    outlier_cards = []
    for row in outliers_raw:
        if not isinstance(row, Mapping):
            continue
        bid = str(row.get("book_id") or "")
        if not bid:
            continue
        outlier_cards.append(
            {
                "book_id": bid,
                "title": title_by_id.get(bid, bid),
                "href": book_report_href_template.format(book_id=bid),
                "reason": row.get("explanation")
                or row.get("reason")
                or "Stood apart from most other books on the overall resemblance score.",
                "score_display": _fmt_score(row.get("mean_composite_similarity") or row.get("score")),
                "n_words_display": _fmt_int(row.get("n_words")),
            }
        )

    # Top pairings in plain language (composite only, highest scores).
    # Collapse likely duplicate editions so they do not dominate the UI.
    duplicate_ids = {
        str(b["book_id"])
        for b in normalized
        if b.get("duplicate_of") or "likely_duplicate" in (b.get("tags") or [])
    }
    notable_pairs = []
    if not comparisons_df.empty and {"book_a", "book_b", "score"}.issubset(comparisons_df.columns):
        comp = comparisons_df.copy()
        if "resemblance_type" in comp.columns:
            comp = comp[comp["resemblance_type"].astype(str) == "composite"]
        comp = comp.sort_values("score", ascending=False)
        kept = 0
        for _, row in comp.iterrows():
            a = str(row["book_a"])
            b = str(row["book_b"])
            is_dup_pair = a in duplicate_ids or b in duplicate_ids
            # Also flag near-identical book_id stems (Beloved / Beloved-2).
            stem_a = a.rsplit("_", 1)[0]
            stem_b = b.rsplit("_", 1)[0]
            base_a = stem_a.split("-")[0].lower()
            base_b = stem_b.split("-")[0].lower()
            likely_edition_pair = base_a == base_b and base_a
            if is_dup_pair or likely_edition_pair:
                # Keep at most one flagged pair so users still see the signal.
                if any(p.get("likely_duplicate") for p in notable_pairs):
                    continue
            notable_pairs.append(
                {
                    "book_a_id": a,
                    "book_b_id": b,
                    "book_a_title": title_by_id.get(a, a),
                    "book_b_title": title_by_id.get(b, b),
                    "book_a_href": book_report_href_template.format(book_id=a),
                    "book_b_href": book_report_href_template.format(book_id=b),
                    "score": row.get("score"),
                    "score_display": _fmt_score(row.get("score")),
                    "score_pct": _fmt_pct(row.get("score") if float(row.get("score") or 0) <= 1 else None),
                    "kind": RESEMBLANCE_LABELS.get("composite", "Overall resemblance"),
                    "explanation": (
                        "Likely duplicate / alternate edition — resemblance is expected."
                        if (is_dup_pair or likely_edition_pair)
                        else (
                            row.get("explanation")
                            or "These two books scored highly on the overall resemblance measure."
                        )
                    ),
                    "likely_duplicate": bool(is_dup_pair or likely_edition_pair),
                }
            )
            kept += 1
            if kept >= 12:
                break

    patterns_raw = patterns if patterns is not None else corpus.get("patterns") or corpus.get("notable_patterns")
    if isinstance(patterns_raw, dict):
        patterns = [patterns_raw]
    else:
        patterns = as_records(patterns_raw)

    # Only advertise resemblance axes that actually have real (non-NaN) data
    # for at least one pair of books. Prefer compare_meta's explicit
    # per-axis pair counts; fall back to the resemblance types actually
    # present in the comparisons table (rows with no score were already
    # dropped upstream, so presence there means real data too).
    compare_meta = corpus.get("compare_meta")
    axis_availability = (
        compare_meta.get("axis_availability")
        if isinstance(compare_meta, Mapping)
        else None
    )
    if isinstance(axis_availability, Mapping) and axis_availability:
        available_axis_keys = {
            k
            for k, v in axis_availability.items()
            if isinstance(v, Mapping) and (v.get("n_pairs_available") or 0) > 0
        }
    elif not comparisons_df.empty and "resemblance_type" in comparisons_df.columns:
        available_axis_keys = set(comparisons_df["resemblance_type"].astype(str).unique())
    else:
        available_axis_keys = set()

    figures = _corpus_figures(normalized, comparisons_df, fingerprints_df, clusters_raw)

    status_counts: dict[str, int] = {}
    for b in normalized:
        status_counts[str(b["status"])] = status_counts.get(str(b["status"]), 0) + 1

    total_words = sum(int(b["n_words"]) for b in normalized if b.get("n_words") is not None)
    summary = dict(
        corpus.get("summary")
        or {
            "n_books": len(normalized),
            "n_completed": sum(
                1 for b in normalized if str(b["status"]).lower() in {"ok", "completed", "success"}
            ),
            "n_failed": sum(
                1 for b in normalized if str(b["status"]).lower() in {"failed", "error"}
            ),
        }
    )
    summary.setdefault("n_books", len(normalized))
    summary["total_words"] = total_words
    summary["total_words_display"] = _fmt_int(total_words)
    summary["n_clusters"] = len(cluster_cards)
    summary["n_outliers"] = len(outlier_cards)

    return {
        "report_kind": "corpus",
        "title": corpus.get("title") or "Your book collection",
        "summary": summary,
        "books": normalized,
        "status_counts": status_counts,
        "comparisons": as_records(comparisons_df),
        "fingerprints": as_records(fingerprints_df),
        "clusters": cluster_cards,
        "outliers": outlier_cards,
        "nearest_neighbors": neighbor_cards,
        "notable_pairs": notable_pairs,
        "patterns": patterns,
        "resemblance_guide": [
            {"key": k, "label": v}
            for k, v in RESEMBLANCE_LABELS.items()
            if k != "composite" and k in available_axis_keys
        ],
        "axis_availability": axis_availability if isinstance(axis_availability, Mapping) else {},
        "comparisons_preview": [],
        "figures": figures,
        "generated_note": (
            "Comparisons measure specific resemblance types (style, topics, pacing, emotion shape, "
            "and wording patterns). A high score means the measurements look alike — not that the "
            "books tell the same story or have the same literary quality."
        ),
        "offline_note": (
            "This page works offline when assets/plotly.min.js is present."
        ),
    }


def render_corpus_html(context: Mapping[str, Any]) -> str:
    return _env().get_template("corpus.html").render(**context)


def write_corpus_html_report(
    output_dir: Path | str,
    corpus: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Path]:
    """Write corpus_report.html and a lightweight book_index.html redirect."""
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    assets = ensure_dir(output_dir / "assets")
    _ensure_local_plotly(assets)

    context = build_corpus_report_context(corpus, **kwargs)
    html = render_corpus_html(context)
    report_path = output_dir / "corpus_report.html"
    index_path = output_dir / "book_index.html"
    report_path.write_text(html, encoding="utf-8")
    # Distinct landing page: redirect to the searchable corpus report rather
    # than writing a byte-identical multi-MB duplicate.
    index_path.write_text(
        (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            "<meta charset=\"utf-8\">\n"
            "<meta http-equiv=\"refresh\" content=\"0; url=corpus_report.html\">\n"
            "<title>Book index</title>\n"
            "<link rel=\"canonical\" href=\"corpus_report.html\">\n"
            "</head>\n<body>\n"
            "<p>Book index moved to "
            "<a href=\"corpus_report.html\">corpus_report.html</a>.</p>\n"
            "</body>\n</html>\n"
        ),
        encoding="utf-8",
    )
    write_json(output_dir / "corpus_report_context.json", {
        k: v for k, v in context.items() if k != "figures"
    })

    # Persist comparison figure JSON for reuse
    fig_dir = ensure_dir(output_dir / "figures")
    for fig in context["figures"]:
        (fig_dir / f"{fig['id']}.json").write_text(
            json.dumps(fig.get("figure_json") or {}, default=str),
            encoding="utf-8",
        )

    return {"corpus_report": report_path, "book_index": index_path}


def _corpus_figures(
    books: list[dict[str, Any]],
    comparisons: Any,
    fingerprints: Any,
    clusters: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    figs: list[dict[str, Any]] = []

    # Book length comparison
    labels = [_as_title(b.get("title") or b.get("book_id") or "book")[:40] for b in books]
    lengths = [_as_count(b.get("n_words")) or 0 for b in books]
    length_fig = {
        "data": [
            {
                "type": "bar",
                "x": labels,
                "y": lengths,
                "marker": {"color": COLORS["accent"]},
                "hovertemplate": "%{x}<br>words=%{y}<extra></extra>",
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": "Book length comparison"},
            "xaxis": {**LAYOUT_BASE["xaxis"], "tickangle": -40, "title": "Book"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Words"},
            "height": max(360, 24 * len(books) + 160) if len(books) > 12 else 420,
        },
    }
    figs.append(
        {
            "id": "book_lengths",
            "title": "Book length comparison",
            "html": _render_figure_html(length_fig, "book_lengths", include_plotlyjs=False, full_html=False, title="Book lengths"),
            "figure_json": length_fig,
            "available": bool(books),
            "signal_kind": "static",
        }
    )

    # Status breakdown
    status_counts: dict[str, int] = {}
    for b in books:
        status_counts[str(b.get("status"))] = status_counts.get(str(b.get("status")), 0) + 1
    status_fig = {
        "data": [
            {
                "type": "pie",
                "labels": list(status_counts.keys()),
                "values": list(status_counts.values()),
                "hole": 0.45,
                "marker": {"colors": COLORS["series"]},
            }
        ],
        "layout": {**LAYOUT_BASE, "title": {"text": "Processing status"}, "height": 380},
    }
    figs.append(
        {
            "id": "status_breakdown",
            "title": "Processing status",
            "html": _render_figure_html(status_fig, "status_breakdown", include_plotlyjs=False, full_html=False, title="Status"),
            "figure_json": status_fig,
            "available": bool(status_counts),
            "signal_kind": "static",
        }
    )

    # Clustering scatter if coordinates present
    cluster_points = []
    for cl in clusters:
        if not isinstance(cl, Mapping):
            continue
        for member in cl.get("members") or cl.get("books") or []:
            if isinstance(member, Mapping) and "x" in member and "y" in member:
                cluster_points.append(
                    {
                        "x": member["x"],
                        "y": member["y"],
                        "label": member.get("book_id") or member.get("title"),
                        "cluster": cl.get("cluster_id") or cl.get("id") or cl.get("label"),
                    }
                )
    if cluster_points:
        by_c: dict[str, list] = {}
        for p in cluster_points:
            by_c.setdefault(str(p["cluster"]), []).append(p)
        traces = []
        for i, (cid, pts) in enumerate(by_c.items()):
            traces.append(
                {
                    "type": "scatter",
                    "mode": "markers+text",
                    "x": [p["x"] for p in pts],
                    "y": [p["y"] for p in pts],
                    "text": [p["label"] for p in pts],
                    "textposition": "top center",
                    "name": f"cluster {cid}",
                    "marker": {"size": 10, "color": COLORS["series"][i % len(COLORS["series"])]},
                }
            )
        cluster_fig = {
            "data": traces,
            "layout": {
                **LAYOUT_BASE,
                "title": {"text": "Corpus clustering"},
                "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Dim 1"},
                "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Dim 2"},
                "height": 480,
            },
        }
        figs.append(
            {
                "id": "clustering",
                "title": "Corpus clustering",
                "html": _render_figure_html(cluster_fig, "clustering", include_plotlyjs=False, full_html=False, title="Clustering"),
                "figure_json": cluster_fig,
                "available": True,
                "signal_kind": "static",
            }
        )

    # Fingerprint similarity heatmap if square matrix-like comparisons
    comp = as_dataframe(comparisons)
    title_lookup = {
        str(b.get("book_id")): _as_title(b.get("title") or b.get("book_id"))[:28]
        for b in books
        if b.get("book_id")
    }
    if not comp.empty:
        if {"book_a", "book_b", "score"}.issubset(set(comp.columns)) or {
            "book_id_a",
            "book_id_b",
            "similarity",
        }.issubset(set(c.lower() for c in comp.columns)):
            a_col = "book_a" if "book_a" in comp.columns else "book_id_a"
            b_col = "book_b" if "book_b" in comp.columns else "book_id_b"
            s_col = "score" if "score" in comp.columns else "similarity"
            # Prefer composite resemblance for the overview heatmap.
            if "resemblance_type" in comp.columns:
                composite = comp[comp["resemblance_type"].astype(str) == "composite"]
                if not composite.empty:
                    comp = composite
            books_ids = sorted(set(comp[a_col].astype(str)) | set(comp[b_col].astype(str)))
            labels = [title_lookup.get(b, b[:24]) for b in books_ids]
            idx = {b: i for i, b in enumerate(books_ids)}
            import numpy as np

            mat = np.eye(len(books_ids))
            for _, row in comp.iterrows():
                i, j = idx[str(row[a_col])], idx[str(row[b_col])]
                val = float(row[s_col])
                mat[i, j] = val
                mat[j, i] = val
            heat = {
                "data": [
                    {
                        "type": "heatmap",
                        "z": mat.tolist(),
                        "x": labels,
                        "y": labels,
                        "colorscale": [
                            [0.0, COLORS["paper"]],
                            [1.0, COLORS["accent"]],
                        ],
                        "hovertemplate": "%{y} × %{x}<br>score=%{z:.2f}<extra></extra>",
                    }
                ],
                "layout": {
                    **LAYOUT_BASE,
                    "title": {"text": "Overall resemblance between books"},
                    "xaxis": {**LAYOUT_BASE["xaxis"], "tickangle": -40, "title": "Book"},
                    "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Book", "autorange": "reversed"},
                    "height": max(480, 18 * len(books_ids) + 160),
                },
            }
            figs.append(
                {
                    "id": "similarity_heatmap",
                    "title": "Overall resemblance between books",
                    "html": _render_figure_html(
                        heat,
                        "similarity_heatmap",
                        include_plotlyjs=False,
                        full_html=False,
                        title="Similarity",
                    ),
                    "figure_json": heat,
                    "available": True,
                    "signal_kind": "static",
                }
            )

    # Silence unused fingerprints unless we want a note
    _ = fingerprints
    return figs
