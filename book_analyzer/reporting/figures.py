"""Plotly figure generation for Book Analyzer visual reports.

Produces offline-capable HTML snippets and Plotly JSON. Prefer embedding
plotly.js locally; CDN is available as a documented fallback.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape as html_escape
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from book_analyzer.reporting._util import (
    as_dataframe,
    coalesce_data,
    ensure_dir,
    numeric_series,
    pick_column,
    position_series,
    safe_float,
)

SignalKind = Literal["raw", "smoothed", "both", "static"]

# Distinctive ink / paper palette (not purple AI defaults)
COLORS = {
    "ink": "#1c1917",
    "muted": "#78716c",
    "accent": "#0f766e",
    "accent2": "#9a3412",
    "accent3": "#a16207",
    "paper": "#f5f0e8",
    "grid": "#d6d3d1",
    "pos": "#0f766e",
    "neg": "#9a3412",
    "series": [
        "#0f766e",
        "#9a3412",
        "#a16207",
        "#1e3a5f",
        "#57534e",
        "#b45309",
        "#115e59",
        "#7f1d1d",
    ],
}

LAYOUT_BASE: dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(245,240,232,0.35)",
    "font": {"family": "Palatino Linotype, Book Antiqua, Palatino, Georgia, serif", "color": COLORS["ink"]},
    "margin": {"l": 56, "r": 24, "t": 48, "b": 48},
    "xaxis": {"gridcolor": COLORS["grid"], "zerolinecolor": COLORS["grid"]},
    "yaxis": {"gridcolor": COLORS["grid"], "zerolinecolor": COLORS["grid"]},
    "legend": {"orientation": "h", "y": 1.12},
}


@dataclass
class FigureResult:
    """One chart artifact."""

    id: str
    title: str
    signal_kind: SignalKind
    html: str
    figure_json: dict[str, Any]
    available: bool = True
    note: str | None = None
    raw_included: bool = False
    smoothed_included: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "signal_kind": self.signal_kind,
            "available": self.available,
            "note": self.note,
            "raw_included": self.raw_included,
            "smoothed_included": self.smoothed_included,
            "figure_json": self.figure_json,
            "html": self.html,
        }


@dataclass
class FigureBundle:
    book_id: str
    figures: list[FigureResult] = field(default_factory=list)
    plotly_js_mode: Literal["embed", "directory", "cdn"] = "directory"

    def by_id(self) -> dict[str, FigureResult]:
        return {f.id: f for f in self.figures}

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "plotly_js_mode": self.plotly_js_mode,
            "figures": [f.to_dict() for f in self.figures],
        }


def generate_book_figures(
    findings: Mapping[str, Any] | None = None,
    *,
    tables: Mapping[str, Any] | None = None,
    book_id: str = "book",
    smoothing_window: int = 11,
    include_smoothed: bool = True,
    plotly_js: Literal["embed", "directory", "cdn", "false"] = "false",
    topics_meta: Mapping[str, Any] | None = None,
    book_dir: Path | str | None = None,
) -> FigureBundle:
    """Generate the full §29 chart set from findings/tables.

    ``plotly_js`` controls how Plotly is referenced inside each snippet:
    - ``false`` (default): assume the host page loads plotly.js once
    - ``directory`` / ``embed`` / ``cdn``: include per Plotly's to_html options
    """
    findings = dict(findings or {})
    tables = dict(tables or findings.get("tables") or {})
    book_id = str(findings.get("book_id") or book_id)
    topics_meta = dict(topics_meta or findings.get("topics_meta") or {})
    topic_labels = _topic_label_map(topics_meta)
    findings, tables = _prepare_figure_inputs(findings, tables, book_dir=book_dir)

    def T(name: str) -> pd.DataFrame:
        return as_dataframe(coalesce_data(tables.get(name), findings.get(name)))

    figures: list[FigureResult] = [
        _chapter_lengths(T("chapters"), book_id),
        _length_distribution(
            T("mechanical") if not T("mechanical").empty else T("sentences"),
            "sentence",
            "n_words",
            "Sentence-length distribution",
        ),
        _length_distribution(T("paragraphs"), "paragraph", "n_words", "Paragraph-length distribution"),
        _trajectory(
            T("sentiment"),
            fig_id="sentiment_trajectory",
            title="Sentiment trajectory",
            value_cols=("compound", "sentiment", "sentiment_score", "vader_compound"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
        ),
        _emotion_trajectories(
            T("emotions"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
        ),
        _trajectory(
            T("volatility") if not T("volatility").empty else pd.DataFrame(),
            fig_id="emotional_volatility",
            title="Emotional volatility",
            value_cols=("volatility", "emotion_volatility", "rolling_std"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
            fallback_df=_derive_volatility(T("sentiment"), T("emotions")),
        ),
        _trajectory(
            # Prefer the persisted "emotion_entropy" column computed by emotion.py
            # itself; there is no "entropy" table. Only fall back to re-deriving
            # entropy from raw intensity/label columns (which would contaminate
            # the figure by mixing intensity-scale columns in) when that column
            # is absent.
            T("emotions"),
            fig_id="emotional_entropy",
            title="Emotional entropy",
            value_cols=("emotion_entropy", "entropy"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
            fallback_df=_derive_entropy(T("emotions")),
        ),
        _trajectory(
            T("pacing"),
            fig_id="pacing_trajectory",
            title="Pacing trajectory",
            value_cols=("pacing_score", "pacing", "composite_pacing"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
        ),
        _trajectory(
            T("dialogue"),
            fig_id="dialogue_density",
            title="Dialogue-density trajectory",
            value_cols=(
                "dialogue_density",
                "dialogue_word_ratio",
                "dialogue_char_ratio",
                "dialogue_ratio",
                "density",
            ),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
        ),
        _trajectory(
            T("syntax"),
            fig_id="syntax_complexity",
            title="Syntactic-complexity trajectory",
            value_cols=("dep_tree_depth_mean", "clause_density"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
        ),
        _trajectory(
            T("lexical_chapter_vocabulary")
            if not T("lexical_chapter_vocabulary").empty
            else T("lexical"),
            fig_id="lexical_diversity",
            title="Lexical-diversity trajectory",
            value_cols=("lexical_diversity", "ttr", "mtld", "hapax_ratio"),
            smoothing_window=smoothing_window,
            include_smoothed=include_smoothed,
            plotly_js=plotly_js,
        ),
        _topic_prevalence(T("topics"), findings, plotly_js=plotly_js, topic_labels=topic_labels),
        _topic_by_chapter(
            T("topics"), T("chapters"), plotly_js=plotly_js, topic_labels=topic_labels
        ),
        _entity_timeline(
            T("entities_timeline") if not T("entities_timeline").empty else T("entities"),
            findings,
            plotly_js=plotly_js,
            chapters=T("chapters"),
        ),
        _cooccurrence_network(findings, plotly_js=plotly_js),
        _similarity_matrix(findings, tables, plotly_js=plotly_js),
        _change_points(findings, tables, plotly_js=plotly_js),
        _stylistic_fingerprint(findings, plotly_js=plotly_js),
        _xray_overview(findings, tables, smoothing_window=smoothing_window, plotly_js=plotly_js),
    ]

    return FigureBundle(
        book_id=book_id,
        figures=figures,
        plotly_js_mode=_bundle_plotly_mode(plotly_js),
    )


def _bundle_plotly_mode(plotly_js: Any) -> Literal["embed", "directory", "cdn"]:
    resolved = resolve_include_plotlyjs(plotly_js)
    if resolved is True:
        return "embed"
    if resolved == "cdn":
        return "cdn"
    return "directory"


def _word_count_from_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).map(lambda t: len(t.split()) if t.strip() else 0)


def _prepare_figure_inputs(
    findings: dict[str, Any],
    tables: dict[str, Any],
    *,
    book_dir: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fill gaps so §29 charts can render from real on-disk artifacts."""
    findings = dict(findings)
    tables = {k: v for k, v in tables.items()}

    # Defense-in-depth: never chart front/back matter or excluded rows.
    _matter = frozenset({"front_matter", "back_matter"})
    for key in ("sentences", "paragraphs", "chapters"):
        frame = as_dataframe(tables.get(key))
        if frame.empty:
            continue
        if "included_in_analysis" in frame.columns:
            frame = frame[frame["included_in_analysis"].fillna(True).astype(bool)]
        if "kind" in frame.columns:
            frame = frame[~frame["kind"].astype(str).isin(_matter)]
        tables[key] = frame

    # Derive chapter lengths when chapters.parquet has text but no n_words.
    chapters = as_dataframe(tables.get("chapters"))
    if not chapters.empty and pick_column(chapters, ("n_words", "word_count", "n_chars", "length")) is None:
        chapters = chapters.copy()
        if "text" in chapters.columns:
            chapters["n_words"] = _word_count_from_text(chapters["text"])
        mech_ch = as_dataframe(tables.get("mechanical_chapter"))
        if not mech_ch.empty and "chapter_id" in mech_ch.columns and "n_words" in mech_ch.columns:
            word_map = (
                mech_ch.dropna(subset=["chapter_id"])
                .groupby("chapter_id", as_index=True)["n_words"]
                .sum()
                .to_dict()
            )
            if "chapter_id" in chapters.columns:
                derived = chapters["chapter_id"].map(word_map)
                chapters["n_words"] = derived.fillna(chapters.get("n_words", 0))
        tables["chapters"] = chapters

    # Paragraph lengths from text when missing.
    paragraphs = as_dataframe(tables.get("paragraphs"))
    if not paragraphs.empty and pick_column(paragraphs, ("n_words", "n_tokens", "n_chars", "length")) is None:
        paragraphs = paragraphs.copy()
        if "text" in paragraphs.columns or "text_preserved" in paragraphs.columns:
            src = paragraphs["text"] if "text" in paragraphs.columns else paragraphs["text_preserved"]
            paragraphs["n_words"] = _word_count_from_text(src)
            tables["paragraphs"] = paragraphs
    elif paragraphs.empty:
        mech_p = as_dataframe(tables.get("mechanical_paragraph"))
        if not mech_p.empty:
            tables["paragraphs"] = mech_p

    # Fingerprint JSON → findings (list-of-dim records or mapping).
    if not findings.get("fingerprint") and not findings.get("stylistic_fingerprint"):
        fp = tables.get("fingerprint")
        if isinstance(fp, Mapping):
            findings["fingerprint"] = fp
        elif book_dir is not None:
            fp_path = Path(book_dir) / "analysis" / "fingerprint.json"
            if fp_path.exists():
                try:
                    findings["fingerprint"] = json.loads(fp_path.read_text(encoding="utf-8"))
                except Exception:
                    pass

    # Co-occurrence edges from parquet (name_a/name_b) → findings list.
    if not findings.get("entity_cooccurrence") and not findings.get("cooccurrence"):
        co = as_dataframe(tables.get("entities_cooccurrence"))
        if not co.empty:
            working = co
            weight_col = next(
                (c for c in ("cooccurrence_count", "weight", "count") if c in co.columns),
                None,
            )
            if weight_col:
                working = co.nlargest(min(200, len(co)), weight_col)
            else:
                working = co.head(200)
            edges = []
            for _, row in working.iterrows():
                src = row.get("name_a") or row.get("source") or row.get("entity_id_a")
                tgt = row.get("name_b") or row.get("target") or row.get("entity_id_b")
                if src is None or tgt is None:
                    continue
                edges.append(
                    {
                        "source": str(src),
                        "target": str(tgt),
                        "weight": float(
                            row.get("cooccurrence_count")
                            or row.get("weight")
                            or row.get("count")
                            or 1
                        ),
                    }
                )
            findings["entity_cooccurrence"] = edges

    # Chapter similarity from embeddings when matrix artifact is absent.
    if findings.get("chapter_similarity") is None and tables.get("chapter_similarity") is None:
        matrix = _chapter_similarity_from_embeddings(book_dir, tables)
        if matrix is not None:
            findings["chapter_similarity"] = matrix

    return findings, tables


def _chapter_similarity_from_embeddings(
    book_dir: Path | str | None,
    tables: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Build a cosine similarity matrix from chapter_embeddings.npy when present."""
    root = Path(book_dir) if book_dir is not None else None
    emb_path = None
    idx_path = None
    if root is not None:
        emb_path = root / "embeddings" / "chapter_embeddings.npy"
        idx_path = root / "embeddings" / "embedding_index.parquet"
    if emb_path is None or not emb_path.exists():
        return None
    try:
        vectors = np.load(emb_path)
    except Exception:
        return None
    if vectors.ndim != 2 or vectors.shape[0] < 2:
        return None
    labels: list[str]
    chapters = as_dataframe(tables.get("chapters"))
    if not chapters.empty and "title" in chapters.columns and len(chapters) == vectors.shape[0]:
        labels = [
            str(t) if str(t).strip() else f"Ch {i+1}"
            for i, t in enumerate(chapters["title"].tolist())
        ]
    elif idx_path is not None and idx_path.exists():
        try:
            idx = pd.read_parquet(idx_path)
            ch = idx[idx["level"].astype(str) == "chapter"].sort_values("row")
            labels = [str(x) for x in ch["id"].tolist()][: vectors.shape[0]]
        except Exception:
            labels = [f"Ch {i+1}" for i in range(vectors.shape[0])]
    else:
        labels = [f"Ch {i+1}" for i in range(vectors.shape[0])]
    if len(labels) != vectors.shape[0]:
        labels = [f"Ch {i+1}" for i in range(vectors.shape[0])]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    unit = vectors / norms
    sim = unit @ unit.T
    np.fill_diagonal(sim, 1.0)
    return {"labels": labels, "matrix": sim.astype(float).tolist()}


def resolve_include_plotlyjs(
    mode: Any = "directory",
    *,
    directory_path: str = "../assets/plotly.min.js",
) -> Any:
    """Map config ``report.include_plotlyjs`` to a Plotly ``to_html`` value.

    Vocabulary (config / aliases):
    - ``directory`` / ``local`` / ``dir``: script tag → *directory_path* (offline)
    - ``embed`` / ``inline`` / ``True``: full plotly.js embedded in each HTML
    - ``cdn``: Plotly CDN URL
    - ``false`` / ``False`` / ``off`` / ``none``: omit Plotly (host provides it)
    """
    if mode is False or mode is None:
        return False
    if mode is True:
        return True
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in {"directory", "local", "dir"}:
            return directory_path
        if key in {"embed", "inline", "true"}:
            return True
        if key == "cdn":
            return "cdn"
        if key in {"false", "off", "none", "no"}:
            return False
        # Bare path ending in .js is passed through (Plotly treats it as a src).
        if key.endswith(".js"):
            return mode
    return directory_path


def write_figures(
    bundle: FigureBundle,
    output_dir: Path | str,
    *,
    include_plotlyjs: Any = "directory",
    embed_plotly_js: bool | None = None,
) -> dict[str, Path]:
    """Write figure HTML/JSON files and optionally a local plotly.min.js copy.

    Standalone figure HTML files live under ``figures/`` and, in ``directory``
    mode, reference sibling ``../assets/plotly.min.js`` so each file is a few
    KB instead of ~4.7MB. The book/corpus index HTML loads the same shared copy.
    """
    output_dir = Path(output_dir)
    fig_dir = ensure_dir(output_dir / "figures")
    assets = ensure_dir(output_dir / "assets")
    written: dict[str, Path] = {}

    # Backward-compat shim for callers still passing embed_plotly_js=
    if embed_plotly_js is not None and include_plotlyjs == "directory":
        include_plotlyjs = True if embed_plotly_js else False

    plotly_arg = resolve_include_plotlyjs(include_plotlyjs)
    needs_local = plotly_arg is True or (
        isinstance(plotly_arg, str) and plotly_arg.endswith(".js") and plotly_arg != "cdn"
    )
    if needs_local:
        js_path = _ensure_local_plotly(assets)
        written["plotly_js"] = js_path

    index: list[dict[str, Any]] = []
    for fig in bundle.figures:
        html_path = fig_dir / f"{fig.id}.html"
        json_path = fig_dir / f"{fig.id}.json"
        standalone = _render_figure_html(
            fig.figure_json if fig.available else _empty_figure(fig.title, fig.note),
            fig.id,
            include_plotlyjs=plotly_arg,
            full_html=True,
            title=fig.title,
        )
        html_path.write_text(standalone, encoding="utf-8")
        json_path.write_text(json.dumps(fig.figure_json, default=_json_default), encoding="utf-8")
        written[fig.id] = html_path
        index.append(
            {
                "id": fig.id,
                "title": fig.title,
                "available": fig.available,
                "signal_kind": fig.signal_kind,
                "note": fig.note,
                "html": f"figures/{fig.id}.html",
                "json": f"figures/{fig.id}.json",
            }
        )

    index_path = fig_dir / "index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    written["index"] = index_path
    return written


def _ensure_local_plotly(assets_dir: Path) -> Path:
    """Copy plotly.min.js next to reports for offline use.

    Prefer a real Plotly bundle. Never leave a tiny comment stub in place of
    the library — browsers treat that as a successful script load, then charts
    silently fail because ``window.Plotly`` never appears.
    """
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    dest = assets_dir / "plotly.min.js"
    if dest.exists() and dest.stat().st_size > 50_000:
        return dest

    candidates: list[Path] = []
    # Vendored copy shipped once with this package (offline-first).
    try:
        from book_analyzer.reporting._util import get_static_dir

        candidates.append(get_static_dir() / "plotly.min.js")
    except Exception:
        candidates.append(Path(__file__).resolve().parent / "static" / "plotly.min.js")
    # Editable/dev symlink: templates/report -> package templates (no assets there).
    candidates.append(
        Path(__file__).resolve().parents[2] / "templates" / "report" / "assets" / "plotly.min.js"
    )
    try:
        import plotly

        try:
            from plotly.offline import get_plotlyjs_path

            candidates.append(Path(get_plotlyjs_path()))
        except Exception:
            pass
        candidates.append(Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js")
    except Exception:
        pass

    for src in candidates:
        try:
            if src.exists() and src.stat().st_size > 50_000:
                shutil.copyfile(src, dest)
                return dest
        except Exception:
            continue

    # Do not write a fake library file. Missing file triggers CDN fallback in
    # the HTML loader (which also verifies window.Plotly after local loads).
    if dest.exists() and dest.stat().st_size < 50_000:
        try:
            dest.unlink()
        except OSError:
            pass
    return dest


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------


def _chapter_lengths(chapters: pd.DataFrame, book_id: str) -> FigureResult:
    fig_id = "chapter_lengths"
    title = "Chapter lengths"
    if chapters.empty:
        return _unavailable(fig_id, title, "No chapter table supplied.")

    chapters = chapters.copy()
    label_col = pick_column(chapters, ("title", "chapter_title", "name", "chapter_id"))
    length_col = pick_column(chapters, ("n_words", "word_count", "n_chars", "char_count", "length"))
    if length_col is None and "text" in chapters.columns:
        chapters["n_words"] = _word_count_from_text(chapters["text"])
        length_col = "n_words"
    if length_col is None:
        return _unavailable(fig_id, title, "No length column in chapters table.")

    labels = (
        chapters[label_col].astype(str)
        if label_col
        else pd.Series([f"Ch {i+1}" for i in range(len(chapters))])
    )
    fig = {
        "data": [
            {
                "type": "bar",
                "x": labels.tolist(),
                "y": pd.to_numeric(chapters[length_col], errors="coerce").tolist(),
                "marker": {"color": COLORS["accent"]},
                "hovertemplate": f"%{{x}}<br>{length_col}=%{{y}}<extra>{book_id}</extra>",
                "name": length_col,
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Chapter", "tickangle": -35},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": length_col},
        },
    }
    return _result(fig_id, title, "static", fig)


def _length_distribution(
    df: pd.DataFrame,
    unit: str,
    preferred_col: str,
    title: str,
) -> FigureResult:
    fig_id = f"{unit}_length_distribution"
    if df.empty:
        return _unavailable(fig_id, title, f"No {unit} table supplied.")
    col = pick_column(df, (preferred_col, "n_tokens", "n_words", "length", "n_chars", "char_count"))
    if col is None:
        return _unavailable(fig_id, title, f"No length column for {unit}s.")
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        return _unavailable(fig_id, title, "Length column empty.")
    fig = {
        "data": [
            {
                "type": "histogram",
                "x": values.tolist(),
                "nbinsx": min(40, max(10, int(values.nunique() ** 0.5 * 2))),
                "marker": {"color": COLORS["accent"], "line": {"color": COLORS["ink"], "width": 0.4}},
                "name": "raw",
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": f"{title} (raw)"},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": col},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Count"},
            "bargap": 0.05,
        },
    }
    return _result(fig_id, title, "raw", fig, raw=True)


def _trajectory(
    df: pd.DataFrame,
    *,
    fig_id: str,
    title: str,
    value_cols: Sequence[str],
    smoothing_window: int,
    include_smoothed: bool,
    plotly_js: str,
    fallback_df: pd.DataFrame | None = None,
) -> FigureResult:
    del plotly_js  # host page decides inclusion; figure JSON is independent
    if df is None or df.empty:
        df = fallback_df if fallback_df is not None else pd.DataFrame()
    if df.empty:
        return _unavailable(fig_id, title, "No trajectory data.")

    y = numeric_series(df, list(value_cols))
    if y.dropna().empty:
        return _unavailable(fig_id, title, f"Missing columns among {list(value_cols)}.")
    x = position_series(df)
    # Align
    mask = y.notna()
    x = x[mask]
    y = y[mask]
    id_col = pick_column(df, ("passage_id", "sentence_id", "paragraph_id", "chapter_id"))
    custom = df.loc[mask, id_col].astype(str).tolist() if id_col else [str(i) for i in range(len(y))]

    traces: list[dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "x": x.tolist(),
            "y": y.tolist(),
            "name": "raw",
            "line": {"color": COLORS["muted"], "width": 1},
            "opacity": 0.55,
            "customdata": custom,
            "hovertemplate": "pos=%{x:.3f}<br>value=%{y:.3f}<br>id=%{customdata}<extra>raw</extra>",
        }
    ]
    smoothed_included = False
    if include_smoothed and len(y) >= 3:
        sm = _smooth(y, smoothing_window)
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "x": x.tolist(),
                "y": sm.tolist(),
                "name": f"smoothed (w={smoothing_window})",
                "line": {"color": COLORS["accent"], "width": 2.4},
                "customdata": custom,
                "hovertemplate": "pos=%{x:.3f}<br>value=%{y:.3f}<br>id=%{customdata}<extra>smoothed</extra>",
            }
        )
        smoothed_included = True

    kind: SignalKind = "both" if smoothed_included else "raw"
    fig = {
        "data": traces,
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": f"{title} — raw vs smoothed" if smoothed_included else f"{title} (raw)"},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Normalized book position"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": title},
        },
    }
    return _result(fig_id, title, kind, fig, raw=True, smoothed=smoothed_included)


def _emotion_trajectories(
    emotions: pd.DataFrame,
    *,
    smoothing_window: int,
    include_smoothed: bool,
    plotly_js: str,
) -> FigureResult:
    del plotly_js
    fig_id = "emotion_trajectories"
    title = "Emotion trajectories"
    if emotions.empty:
        return _unavailable(fig_id, title, "No emotions table.")

    emo_cols = [
        c
        for c in emotions.columns
        if c.lower()
        in {
            "joy",
            "sadness",
            "anger",
            "fear",
            "surprise",
            "disgust",
            "trust",
            "anticipation",
            "neutral",
            "love",
            "optimism",
        }
    ]
    if not emo_cols:
        # take numeric columns excluding ids/positions
        skip = {"position", "norm_pos", "index", "ord"}
        emo_cols = [
            c
            for c in emotions.columns
            if c.lower() not in skip and emotions[c].dtype.kind in "fcib" and "id" not in c.lower()
        ][:8]
    if not emo_cols:
        return _unavailable(fig_id, title, "No emotion score columns.")

    x = position_series(emotions)
    traces: list[dict[str, Any]] = []
    for i, col in enumerate(emo_cols):
        y = pd.to_numeric(emotions[col], errors="coerce")
        color = COLORS["series"][i % len(COLORS["series"])]
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "x": x.tolist(),
                "y": y.tolist(),
                "name": f"{col} (raw)",
                "line": {"color": color, "width": 1},
                "opacity": 0.35,
                "legendgroup": col,
            }
        )
        if include_smoothed and y.notna().sum() >= 3:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "x": x.tolist(),
                    "y": _smooth(y, smoothing_window).tolist(),
                    "name": f"{col} (smoothed)",
                    "line": {"color": color, "width": 2.2},
                    "legendgroup": col,
                }
            )
    fig = {
        "data": traces,
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": f"{title} — raw (faint) vs smoothed"},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Normalized book position"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Score"},
        },
    }
    return _result(fig_id, title, "both", fig, raw=True, smoothed=include_smoothed)


def _topic_label_map(topics_meta: Mapping[str, Any] | None) -> dict[int, str]:
    """Map topic_id → human label from topics_meta.json."""
    out: dict[int, str] = {}
    if not isinstance(topics_meta, Mapping):
        return out
    records = topics_meta.get("topics")
    if not isinstance(records, Sequence):
        return out
    for rec in records:
        if not isinstance(rec, Mapping) or rec.get("topic_id") is None:
            continue
        try:
            tid = int(rec["topic_id"])
        except (TypeError, ValueError):
            continue
        label = rec.get("label") or rec.get("name")
        if label is None and isinstance(rec.get("terms"), Sequence) and rec["terms"]:
            label = "_".join(str(t) for t in list(rec["terms"])[:4])
        out[tid] = str(label) if label is not None else str(tid)
    return out


def _annotate_topic_labels(topics: pd.DataFrame, topic_labels: Mapping[int, str]) -> pd.DataFrame:
    """Ensure a ``topic_label`` column exists (from topic_id + label map)."""
    df = topics.copy()
    if "topic_label" in df.columns and df["topic_label"].notna().any():
        return df
    tid_col = pick_column(df, ("topic_id",))
    if not tid_col:
        return df
    labels = topic_labels or {}

    def _label(v: Any) -> str:
        try:
            tid = int(v)
        except (TypeError, ValueError):
            return str(v)
        if tid < 0:
            return "outlier"
        return labels.get(tid, f"topic_{tid}")

    df["topic_label"] = df[tid_col].map(_label)
    return df


def _topic_prevalence(
    topics: pd.DataFrame,
    findings: Mapping[str, Any],
    *,
    plotly_js: str,
    topic_labels: Mapping[int, str] | None = None,
) -> FigureResult:
    del plotly_js
    fig_id = "topic_prevalence"
    title = "Topic prevalence over book position"
    prevalence = findings.get("topic_prevalence")
    if prevalence is not None:
        df = as_dataframe(prevalence)
    else:
        df = topics
    if df.empty:
        return _unavailable(fig_id, title, "No topic prevalence data.")

    df = _annotate_topic_labels(df, topic_labels or {})
    pos = position_series(df)

    # Prefer long-form assignments (topic_id + probability) over treating topic_id
    # itself as a continuous prevalence weight.
    label_col = pick_column(df, ("topic_label", "topic_name", "topic", "label"))
    weight_col = pick_column(df, ("weight", "probability", "prevalence", "score"))
    tid_col = pick_column(df, ("topic_id",))
    if label_col and (weight_col or tid_col):
        tmp = df.copy()
        tmp["_pos"] = pos
        # Drop outlier / weak rows when a status column is present.
        if "status" in tmp.columns:
            assigned = tmp[tmp["status"].astype(str).str.lower().eq("assigned")]
            if not assigned.empty:
                tmp = assigned
        if tid_col is not None:
            tmp = tmp[pd.to_numeric(tmp[tid_col], errors="coerce").fillna(-1) >= 0]
        if tmp.empty:
            return _unavailable(fig_id, title, "No confidently assigned topics.")
        n_bins = min(30, max(5, len(tmp) // 5))
        tmp["_bin"] = pd.cut(tmp["_pos"], bins=n_bins, labels=False)
        if weight_col:
            pivot = tmp.pivot_table(
                index="_bin", columns=label_col, values=weight_col, aggfunc="mean"
            )
        else:
            pivot = tmp.groupby(["_bin", label_col]).size().unstack(fill_value=0)
            # Convert counts to within-bin share so the chart reads as prevalence.
            row_sums = pivot.sum(axis=1).replace(0, np.nan)
            pivot = pivot.div(row_sums, axis=0).fillna(0)
        # Keep top topics by overall mass.
        top = pivot.sum(axis=0).sort_values(ascending=False).head(10).index
        pivot = pivot[top]
        fig = {
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines",
                    "stackgroup": "one",
                    "x": pivot.index.tolist(),
                    "y": pivot[col].fillna(0).tolist(),
                    "name": str(col),
                    "line": {"color": COLORS["series"][i % len(COLORS["series"])], "width": 1},
                }
                for i, col in enumerate(pivot.columns)
            ],
            "layout": {
                **LAYOUT_BASE,
                "title": {"text": title},
                "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Position bin"},
                "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Prevalence"},
            },
        }
        return _result(fig_id, title, "raw", fig, raw=True)

    topic_cols = [
        c
        for c in df.columns
        if c.lower().startswith("topic")
        and c.lower() not in {"topic_id", "topic_label", "topic_name", "topic"}
        and df[c].dtype.kind in "fcib"
    ]
    if not topic_cols:
        return _unavailable(fig_id, title, "Could not locate topic weight columns.")

    traces = []
    for i, col in enumerate(topic_cols[:10]):
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "stackgroup": "one",
                "x": pos.tolist(),
                "y": pd.to_numeric(df[col], errors="coerce").fillna(0).tolist(),
                "name": col,
                "line": {"width": 0.5, "color": COLORS["series"][i % len(COLORS["series"])]},
            }
        )
    fig = {
        "data": traces,
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Normalized book position"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Prevalence"},
        },
    }
    return _result(fig_id, title, "raw", fig, raw=True)


def _topic_by_chapter(
    topics: pd.DataFrame,
    chapters: pd.DataFrame,
    *,
    plotly_js: str,
    topic_labels: Mapping[int, str] | None = None,
) -> FigureResult:
    del plotly_js, chapters
    fig_id = "topic_by_chapter"
    title = "Topic-by-chapter heatmap"
    if topics.empty:
        return _unavailable(fig_id, title, "No topics table.")
    topics = _annotate_topic_labels(topics, topic_labels or {})
    ch_col = pick_column(topics, ("chapter_id", "chapter_index", "chapter"))
    topic_col = pick_column(
        topics, ("topic_label", "topic_name", "topic", "label", "topic_id")
    )
    weight_col = pick_column(topics, ("weight", "probability", "prevalence", "score", "count"))
    if not (ch_col and topic_col):
        return _unavailable(fig_id, title, "Need chapter and topic columns.")
    working = topics
    if "status" in working.columns:
        assigned = working[working["status"].astype(str).str.lower().eq("assigned")]
        if not assigned.empty:
            working = assigned
    if "topic_id" in working.columns:
        working = working[pd.to_numeric(working["topic_id"], errors="coerce").fillna(-1) >= 0]
    if working.empty:
        return _unavailable(fig_id, title, "No confidently assigned topics.")
    if weight_col:
        pivot = working.pivot_table(
            index=ch_col, columns=topic_col, values=weight_col, aggfunc="mean"
        )
    else:
        pivot = working.groupby([ch_col, topic_col]).size().unstack(fill_value=0)
    if pivot.empty:
        return _unavailable(fig_id, title, "Empty topic×chapter pivot.")
    # Keep densest topics / first chapters for readability.
    if pivot.shape[1] > 15:
        top_cols = pivot.sum(axis=0).sort_values(ascending=False).head(15).index
        pivot = pivot[top_cols]
    pivot = pivot.iloc[:40]
    fig = {
        "data": [
            {
                "type": "heatmap",
                "z": pivot.values.tolist(),
                "x": [str(c) for c in pivot.columns.tolist()],
                "y": [str(i) for i in pivot.index.tolist()],
                "colorscale": [
                    [0.0, COLORS["paper"]],
                    [0.5, "#5eead4"],
                    [1.0, COLORS["accent"]],
                ],
                "hovertemplate": "chapter=%{y}<br>topic=%{x}<br>value=%{z:.3f}<extra></extra>",
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Topic"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Chapter", "autorange": "reversed"},
        },
    }
    return _result(fig_id, title, "static", fig)


def _entity_timeline(
    entities: pd.DataFrame,
    findings: Mapping[str, Any],
    *,
    plotly_js: str,
    chapters: pd.DataFrame | None = None,
) -> FigureResult:
    del plotly_js
    fig_id = "entity_timeline"
    title = "Entity-presence timeline"
    timeline = findings.get("entity_timeline")
    df = as_dataframe(timeline) if timeline is not None else entities
    if df.empty:
        return _unavailable(fig_id, title, "No entity timeline data.")

    name_col = pick_column(df, ("entity", "name", "canonical_name", "text"))
    pos_col = pick_column(df, ("position", "norm_pos", "start_pos", "first_pos"))
    if name_col is None:
        return _unavailable(fig_id, title, "No entity name column.")

    # Top entities by frequency
    counts = df[name_col].astype(str).value_counts().head(12)
    top_names = set(counts.index)
    subset = df[df[name_col].astype(str).isin(top_names)].copy()
    if pos_col:
        subset["_pos"] = pd.to_numeric(subset[pos_col], errors="coerce")
    elif "chapter_id" in subset.columns:
        chapter_order: dict[str, float] = {}
        ch = chapters if chapters is not None else pd.DataFrame()
        if not ch.empty and "chapter_id" in ch.columns:
            for i, cid in enumerate(ch["chapter_id"].astype(str).tolist()):
                chapter_order[cid] = (i + 0.5) / max(len(ch), 1)
        else:
            unique = [c for c in subset["chapter_id"].astype(str).unique() if c and c != "nan"]
            for i, cid in enumerate(sorted(unique)):
                chapter_order[cid] = (i + 0.5) / max(len(unique), 1)
        subset["_pos"] = subset["chapter_id"].astype(str).map(chapter_order)
    else:
        subset["_pos"] = position_series(subset)

    traces = []
    for i, name in enumerate(counts.index):
        rows = subset[subset[name_col].astype(str) == name]
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "x": rows["_pos"].tolist(),
                "y": [name] * len(rows),
                "name": name,
                "marker": {
                    "size": 8,
                    "color": COLORS["series"][i % len(COLORS["series"])],
                    "opacity": 0.75,
                },
                "hovertemplate": (
                    f"{html_escape(str(name), quote=True)}"
                    f"<br>pos=%{{x:.3f}}<extra></extra>"
                ),
            }
        )
    fig = {
        "data": traces,
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Normalized book position"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Entity"},
            "showlegend": False,
            "height": max(360, 28 * len(counts) + 120),
        },
    }
    return _result(fig_id, title, "raw", fig, raw=True)


def _cooccurrence_network(findings: Mapping[str, Any], *, plotly_js: str) -> FigureResult:
    del plotly_js
    fig_id = "cooccurrence_network"
    title = "Entity co-occurrence network"
    edges_raw = findings.get("entity_cooccurrence") or findings.get("cooccurrence") or []
    edges = [e for e in edges_raw if isinstance(e, Mapping)]
    if not edges:
        return _unavailable(fig_id, title, "No co-occurrence edges.")

    # Build simple force-free circular layout without networkx hard dependency at import time
    nodes: dict[str, int] = {}
    for e in edges:
        s, t = str(e.get("source")), str(e.get("target"))
        if s not in nodes:
            nodes[s] = len(nodes)
        if t not in nodes:
            nodes[t] = len(nodes)
    n = max(len(nodes), 1)
    coords = {}
    for name, idx in nodes.items():
        ang = 2 * np.pi * idx / n
        coords[name] = (float(np.cos(ang)), float(np.sin(ang)))

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for e in edges[:200]:
        s, t = str(e.get("source")), str(e.get("target"))
        x0, y0 = coords[s]
        x1, y1 = coords[t]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    node_x = [coords[n][0] for n in nodes]
    node_y = [coords[n][1] for n in nodes]
    node_text = list(nodes.keys())

    fig = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "x": edge_x,
                "y": edge_y,
                "line": {"width": 0.8, "color": COLORS["grid"]},
                "hoverinfo": "none",
                "showlegend": False,
            },
            {
                "type": "scatter",
                "mode": "markers+text",
                "x": node_x,
                "y": node_y,
                "text": node_text,
                "textposition": "top center",
                "marker": {"size": 14, "color": COLORS["accent"], "line": {"width": 1, "color": COLORS["ink"]}},
                "hovertemplate": "%{text}<extra></extra>",
                "showlegend": False,
            },
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "height": 520,
        },
    }
    return _result(fig_id, title, "static", fig)


def _similarity_matrix(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any],
    *,
    plotly_js: str,
) -> FigureResult:
    del plotly_js
    fig_id = "chapter_similarity"
    title = "Semantic chapter-similarity matrix"
    matrix = findings.get("chapter_similarity") or tables.get("chapter_similarity")
    if matrix is None:
        return _unavailable(fig_id, title, "No chapter similarity matrix.")

    labels: list[str] | None = None
    if isinstance(matrix, Mapping) and "matrix" in matrix:
        labels = [str(x) for x in matrix.get("labels") or []]
        z = np.asarray(matrix["matrix"], dtype=float)
    else:
        df = as_dataframe(matrix)
        if df.empty:
            return _unavailable(fig_id, title, "Empty similarity matrix.")
        if df.shape[0] == df.shape[1]:
            z = df.to_numpy(dtype=float)
            labels = [str(c) for c in df.columns]
        else:
            return _unavailable(fig_id, title, "Similarity matrix must be square.")

    if labels is None or len(labels) != z.shape[0]:
        labels = [f"Ch {i+1}" for i in range(z.shape[0])]
    fig = {
        "data": [
            {
                "type": "heatmap",
                "z": z.tolist(),
                "x": labels,
                "y": labels,
                "colorscale": [
                    [0.0, COLORS["paper"]],
                    [0.5, "#99f6e4"],
                    [1.0, COLORS["accent"]],
                ],
                "zmin": 0,
                "zmax": 1,
                "hovertemplate": "%{y} × %{x}<br>sim=%{z:.3f}<extra></extra>",
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Chapter"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Chapter", "autorange": "reversed"},
            "height": max(420, 18 * len(labels) + 160),
        },
    }
    return _result(fig_id, title, "static", fig)


def _change_points(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any],
    *,
    plotly_js: str,
) -> FigureResult:
    del plotly_js
    fig_id = "change_points"
    title = "Structural change points"
    cps = as_dataframe(coalesce_data(tables.get("change_points"), findings.get("change_points")))
    if cps.empty:
        return _unavailable(fig_id, title, "No change-point records.")

    pos = position_series(cps)
    score_col = pick_column(cps, ("score", "strength", "magnitude", "combined_score"))
    y = pd.to_numeric(cps[score_col], errors="coerce") if score_col else pd.Series([1.0] * len(cps))
    label_col = pick_column(cps, ("signals", "metrics", "label", "description"))
    texts = cps[label_col].astype(str).tolist() if label_col else ["change"] * len(cps)
    id_col = pick_column(cps, ("passage_id", "chapter_id", "sentence_id"))
    custom = cps[id_col].astype(str).tolist() if id_col else texts

    fig = {
        "data": [
            {
                "type": "scatter",
                "mode": "markers",
                "x": pos.tolist(),
                "y": y.fillna(1).tolist(),
                "text": texts,
                "customdata": custom,
                "marker": {
                    "size": 12,
                    "color": COLORS["accent2"],
                    "symbol": "diamond",
                    "line": {"width": 1, "color": COLORS["ink"]},
                },
                "hovertemplate": "pos=%{x:.3f}<br>score=%{y:.3f}<br>%{text}<br>id=%{customdata}<extra></extra>",
                "name": "change points",
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Normalized book position"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": score_col or "flag"},
        },
    }
    return _result(fig_id, title, "raw", fig, raw=True)


def _stylistic_fingerprint(findings: Mapping[str, Any], *, plotly_js: str) -> FigureResult:
    del plotly_js
    fig_id = "stylistic_fingerprint"
    title = "Stylistic fingerprint"
    fp = findings.get("stylistic_fingerprint") or findings.get("fingerprint") or {}
    dims_raw: Any = fp
    if isinstance(fp, Mapping) and "dimensions" in fp:
        dims_raw = fp["dimensions"]
    elif isinstance(fp, Mapping) and "profile" in fp and isinstance(fp["profile"], Mapping):
        dims_raw = fp["profile"]

    items: list[tuple[str, float]] = []
    if isinstance(dims_raw, Mapping):
        for k, v in dims_raw.items():
            if isinstance(v, Mapping) and "value" in v:
                num = safe_float(v.get("value"))
            else:
                num = safe_float(v)
            if num is not None:
                items.append((str(k), num))
    elif isinstance(dims_raw, Sequence):
        for rec in dims_raw:
            if not isinstance(rec, Mapping):
                continue
            if rec.get("available") is False:
                continue
            name = rec.get("dimension") or rec.get("name") or rec.get("id")
            num = safe_float(rec.get("value") or rec.get("score"))
            if name is not None and num is not None:
                items.append((str(name), num))

    if not items:
        return _unavailable(fig_id, title, "No stylistic fingerprint dimensions.")

    # Normalize wildly different scales onto 0–1 for radar readability.
    values_raw = [v for _, v in items]
    lo, hi = min(values_raw), max(values_raw)
    if hi - lo < 1e-12:
        values = [0.5 for _ in values_raw]
    else:
        values = [(v - lo) / (hi - lo) for v in values_raw]
    labels = [k.replace("_", " ") for k, _ in items]
    # Limit radar clutter
    if len(labels) > 12:
        # keep highest absolute normalized extremity around 0.5
        scored = sorted(
            zip(labels, values, values_raw),
            key=lambda t: abs(t[1] - 0.5),
            reverse=True,
        )[:12]
        labels = [t[0] for t in scored]
        values = [t[1] for t in scored]

    fig = {
        "data": [
            {
                "type": "scatterpolar",
                "r": values + [values[0]],
                "theta": labels + [labels[0]],
                "fill": "toself",
                "name": "fingerprint",
                "line": {"color": COLORS["accent"]},
                "fillcolor": "rgba(15,118,110,0.25)",
                "hovertemplate": "%{theta}: %{r:.2f} (normalized)<extra></extra>",
            }
        ],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "polar": {
                "bgcolor": "rgba(245,240,232,0.5)",
                "radialaxis": {"visible": True, "gridcolor": COLORS["grid"], "range": [0, 1]},
                "angularaxis": {"gridcolor": COLORS["grid"]},
            },
            "showlegend": False,
            "height": 480,
        },
    }
    return _result(fig_id, title, "static", fig)


def _xray_overview(
    findings: Mapping[str, Any],
    tables: Mapping[str, Any],
    *,
    smoothing_window: int,
    plotly_js: str,
) -> FigureResult:
    del plotly_js
    fig_id = "xray_overview"
    title = "Combined book X-ray overview"

    series_specs = [
        ("sentiment", ("compound", "sentiment", "sentiment_score"), COLORS["accent"]),
        ("pacing", ("pacing_score", "pacing"), COLORS["accent2"]),
        ("dialogue", ("dialogue_density", "dialogue_word_ratio", "dialogue_ratio"), COLORS["accent3"]),
        ("syntax", ("dep_tree_depth_mean", "clause_density"), COLORS["series"][3]),
        ("lexical_chapter_vocabulary", ("lexical_diversity", "ttr"), COLORS["series"][4]),
    ]
    traces: list[dict[str, Any]] = []
    for name, cols, color in series_specs:
        df = as_dataframe(coalesce_data(tables.get(name), findings.get(name)))
        if df.empty:
            continue
        y = numeric_series(df, list(cols))
        if y.dropna().empty:
            continue
        x = position_series(df)
        y_norm = _minmax(y)
        sm = _smooth(y_norm, smoothing_window)
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "x": x.tolist(),
                "y": sm.tolist(),
                "name": f"{name} (smoothed, min-max)",
                "line": {"color": color, "width": 2.2},
            }
        )
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "x": x.tolist(),
                "y": y_norm.tolist(),
                "name": f"{name} (raw, min-max)",
                "line": {"color": color, "width": 1},
                "opacity": 0.25,
                "showlegend": False,
            }
        )

    # Overlay change points as vertical markers via secondary trace
    cps = as_dataframe(coalesce_data(tables.get("change_points"), findings.get("change_points")))
    if not cps.empty:
        pos = position_series(cps)
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "x": pos.tolist(),
                "y": [1.05] * len(pos),
                "name": "change points",
                "marker": {"symbol": "line-ns", "size": 14, "color": COLORS["ink"], "line": {"width": 2}},
                "hovertemplate": "change @ %{x:.3f}<extra></extra>",
            }
        )

    if not traces:
        return _unavailable(fig_id, title, "Insufficient trajectories for X-ray overview.")

    fig = {
        "data": traces,
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": f"{title} — normalized raw (faint) + smoothed"},
            "xaxis": {**LAYOUT_BASE["xaxis"], "title": "Normalized book position"},
            "yaxis": {**LAYOUT_BASE["yaxis"], "title": "Min–max normalized signal", "range": [-0.05, 1.15]},
            "height": 520,
        },
    }
    return _result(fig_id, title, "both", fig, raw=True, smoothed=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _smooth(series: pd.Series, window: int) -> pd.Series:
    w = max(3, int(window) | 1)  # odd window
    return series.astype(float).rolling(window=w, center=True, min_periods=1).mean()


def _minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return s * 0.0
    return (s - lo) / (hi - lo)


def _derive_volatility(sentiment: pd.DataFrame, emotions: pd.DataFrame) -> pd.DataFrame:
    src = sentiment if not sentiment.empty else emotions
    if src.empty:
        return pd.DataFrame()
    col = pick_column(src, ("compound", "sentiment", "sentiment_score", "joy", "anger"))
    if col is None:
        return pd.DataFrame()
    y = pd.to_numeric(src[col], errors="coerce")
    vol = y.rolling(window=11, center=True, min_periods=3).std()
    out = pd.DataFrame({"position": position_series(src), "volatility": vol})
    id_col = pick_column(src, ("passage_id", "sentence_id"))
    if id_col:
        out["passage_id"] = src[id_col].values
    return out


def _derive_entropy(emotions: pd.DataFrame) -> pd.DataFrame:
    if emotions.empty:
        return pd.DataFrame()
    emo_cols = [
        c
        for c in emotions.columns
        if emotions[c].dtype.kind in "fcib" and "id" not in c.lower() and c.lower() not in {"position", "norm_pos"}
    ][:8]
    if len(emo_cols) < 2:
        return pd.DataFrame()
    mat = emotions[emo_cols].astype(float).to_numpy()
    # row-wise softmax-ish normalize then Shannon entropy
    mat = np.clip(mat, 0, None)
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    p = mat / row_sums
    ent = -(p * np.log(p + 1e-12)).sum(axis=1)
    out = pd.DataFrame({"position": position_series(emotions), "entropy": ent})
    return out


def _unavailable(fig_id: str, title: str, note: str) -> FigureResult:
    fig = _empty_figure(title, note)
    return FigureResult(
        id=fig_id,
        title=title,
        signal_kind="static",
        html=_render_figure_html(fig, fig_id, include_plotlyjs=False, full_html=False, title=title),
        figure_json=fig,
        available=False,
        note=note,
    )


def _empty_figure(title: str, note: str | None = None) -> dict[str, Any]:
    return {
        "data": [],
        "layout": {
            **LAYOUT_BASE,
            "title": {"text": title},
            "annotations": [
                {
                    "text": note or "Unavailable",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.5,
                    "y": 0.5,
                    "showarrow": False,
                    "font": {"size": 14, "color": COLORS["muted"]},
                }
            ],
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
        },
    }


def _result(
    fig_id: str,
    title: str,
    kind: SignalKind,
    fig: dict[str, Any],
    *,
    raw: bool = False,
    smoothed: bool = False,
    note: str | None = None,
) -> FigureResult:
    html = _render_figure_html(fig, fig_id, include_plotlyjs=False, full_html=False, title=title)
    return FigureResult(
        id=fig_id,
        title=title,
        signal_kind=kind,
        html=html,
        figure_json=fig,
        available=True,
        note=note,
        raw_included=raw,
        smoothed_included=smoothed,
    )


def _render_figure_html(
    fig: dict[str, Any],
    div_id: str,
    *,
    include_plotlyjs: Any,
    full_html: bool,
    title: str,
) -> str:
    try:
        import plotly.graph_objects as go

        figure = go.Figure(fig)
        return figure.to_html(
            include_plotlyjs=include_plotlyjs,
            full_html=full_html,
            div_id=div_id,
            config={
                "displayModeBar": True,
                "responsive": True,
                "toImageButtonOptions": {"format": "png", "filename": div_id},
            },
        )
    except Exception:
        # Fallback: JSON + loader stub (host must provide Plotly).
        # Sanitize the DOM/JS id to a safe token so title/id never break out of
        # attributes or script context (book titles can be attacker-influenced).
        payload = json.dumps(fig, default=_json_default)
        js_key = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(div_id)) or "fig"
        safe_title = html_escape(str(title), quote=True)
        return (
            f'<div id="{js_key}" class="js-plotly-plot" title="{safe_title}"></div>\n'
            f"<script>\n"
            f"window.__BA_FIG_{js_key} = {payload};\n"
            f"(function() {{\n"
            f"  var spec = window.__BA_FIG_{js_key};\n"
            f"  var el = document.getElementById('{js_key}');\n"
            f"  if (window.Plotly) {{\n"
            f"    Plotly.newPlot(el, spec.data, spec.layout, {{responsive: true}});\n"
            f"  }} else if (el) {{\n"
            f"    el.textContent = 'Plotly unavailable (offline asset missing).';\n"
            f"  }}\n"
            f"}})();\n"
            f"</script>\n"
        )


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    return str(obj)
