#!/usr/bin/env python3
"""Export curated JSON packs from outputs/ into web/public/data/ for the React UI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
WEB_DATA = ROOT / "web" / "public" / "data"


def nv(obj):
    if isinstance(obj, dict):
        return obj.get("normalized") or obj.get("original") or ""
    return obj or ""


def strip_html(s: str) -> str:
    if not s:
        return ""
    return re.sub(r"<[^>]+>", "", str(s)).strip()


def to_num(x):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    except Exception:
        return None


def sanitize(obj):
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def clean_title_authors(title: str, authors: list[str]) -> tuple[str, list[str]]:
    authors = [a for a in authors if a and "chenjin" not in a.lower() and a.lower() != title.lower()]
    if "Brave New World" in title and authors == ["Brave New World"]:
        return "Brave New World", ["Aldous Huxley"]
    if title.startswith("Aldous Huxley - "):
        return title.replace("Aldous Huxley - ", ""), ["Aldous Huxley"]
    if title.startswith("Lee, Harper"):
        return "To Kill a Mockingbird", ["Harper Lee"]
    if "Slaughterhouse-Five Publ" in title:
        title = "Slaughterhouse-Five"
    if title.startswith("1997 "):
        title = title[5:]
    if "(Vintage" in title:
        title = title.split("(")[0].strip()
    if "(Penguin)" in title:
        title = title.replace("(Penguin)", "").strip()
        if title == "1984":
            title = "Nineteen Eighty-Four"
    return title, authors


def scrub_description(desc: str) -> str:
    """Never export publisher jacket copy into the public web gallery.

    Descriptions in EPUB metadata are often copyrighted marketing blurbs.
    The UI works fine without them.
    """
    return ""


_ABS_PATH_RE = re.compile(
    r"(?:Source EPUB:\s*`?)?(?:/[^\s`]+|(?:[A-Za-z]:)\\[^\s`]+)",
)


def redact_local_paths(text: str) -> str:
    """Replace absolute filesystem paths with filenames only."""
    if not text or not isinstance(text, str):
        return text

    def _repl(m: re.Match[str]) -> str:
        raw = m.group(0)
        prefix = ""
        body = raw
        if raw.lower().startswith("source epub:"):
            # Keep the label; rewrite only the path portion.
            parts = raw.split(":", 1)
            prefix = parts[0] + ": "
            body = parts[1].lstrip(" `")
        name = Path(body.strip("`")).name
        if prefix:
            return f"{prefix}`{name}`"
        return name

    return _ABS_PATH_RE.sub(_repl, text)


def scrub_written_report(written: dict | None) -> dict | None:
    """Remove evidence excerpts (raw book text) from the UI pack.

    Keeps metric narrative paragraphs/bullets. Evidence passage text must not
    reach the frontend; front/back matter must not either. Also redacts any
    absolute local paths that may appear in older reports.
    """
    if not written or not isinstance(written, dict):
        return written
    sections = []
    for sec in written.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        # Drop the dedicated evidence-passages section entirely.
        if sec.get("key") == "evidence":
            continue
        cleaned = {
            "key": sec.get("key"),
            "title": sec.get("title"),
            "available": sec.get("available"),
            "paragraphs": [redact_local_paths(p) for p in (sec.get("paragraphs") or [])],
            "bullets": [redact_local_paths(b) for b in (sec.get("bullets") or [])],
            # Intentionally omit evidence — contains literary body excerpts.
        }
        sections.append(cleaned)
    return {
        "book_id": written.get("book_id"),
        "title": written.get("title"),
        "generation_mode": written.get("generation_mode"),
        "schema_version": written.get("schema_version"),
        "sections": sections,
    }


def load_fingerprint_dims() -> tuple[list[str], dict[str, str]]:
    """Discover fingerprint dimensions from the first available book pack."""
    books_root = OUT / "books"
    if not books_root.exists():
        return [], {}
    for book_dir in sorted(books_root.iterdir()):
        fp_path = book_dir / "analysis" / "fingerprint.json"
        if not fp_path.exists():
            continue
        sample_fp = json.loads(fp_path.read_text())
        dims = sample_fp.get("dimensions") or []
        if not dims:
            continue
        dim_names = [d["dimension"] for d in dims if d.get("dimension")]
        dim_docs = {
            d["dimension"]: d.get("documentation")
            or sample_fp.get("dimension_docs", {}).get(d["dimension"])
            or ""
            for d in dims
            if d.get("dimension")
        }
        return dim_names, dim_docs
    return [], {}


def load_similarity_matrix(path: Path) -> dict | None:
    """Load a square labeled similarity matrix, or None if unusable."""
    df = pd.read_parquet(path)
    col_ids = [str(c) for c in df.columns]
    idx_ids = [str(i) for i in df.index]
    if set(col_ids) == set(idx_ids) and len(col_ids) >= 2:
        ids = sorted(col_ids)
        matrix = df.loc[ids, ids].fillna(0).astype(float).values.tolist()
        return {"ids": ids, "matrix": matrix}
    # Columns look like book ids but index is a RangeIndex / placeholder
    if (
        df.shape[0] == df.shape[1]
        and df.shape[0] >= 2
        and all("_" in c for c in col_ids)
    ):
        return {"ids": col_ids, "matrix": df.fillna(0).astype(float).values.tolist()}
    return None


def matrix_from_comparisons(comparisons: pd.DataFrame, resemblance: str) -> dict | None:
    """Rebuild a symmetric matrix from pairwise comparison rows."""
    if comparisons.empty or "resemblance_type" not in comparisons.columns:
        return None
    sub = comparisons[comparisons["resemblance_type"] == resemblance]
    if sub.empty:
        return None
    ids = sorted(set(map(str, sub["book_a"])) | set(map(str, sub["book_b"])))
    if len(ids) < 2:
        return None
    index = {bid: i for i, bid in enumerate(ids)}
    n = len(ids)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 1.0
    for _, row in sub.iterrows():
        i = index[str(row["book_a"])]
        j = index[str(row["book_b"])]
        score = to_num(row.get("score")) or 0.0
        matrix[i][j] = score
        matrix[j][i] = score
    return {"ids": ids, "matrix": matrix}


def neighbors_from_matrix(sim: dict, limit: int = 5) -> dict[str, list]:
    ids = sim["ids"]
    matrix = sim["matrix"]
    out: dict[str, list] = {}
    for i, bid in enumerate(ids):
        ranked = sorted(
            ((ids[j], float(matrix[i][j])) for j in range(len(ids)) if j != i),
            key=lambda x: -x[1],
        )[:limit]
        out[bid] = [
            {"neighbor_book_id": nid, "score": score, "rank": rank + 1}
            for rank, (nid, score) in enumerate(ranked)
        ]
    return out


def parse_neighbor_entries(nn_raw) -> list[dict]:
    """Normalize nearest-neighbor JSON (list of rows or dict-of-lists)."""
    if isinstance(nn_raw, list):
        return [e for e in nn_raw if isinstance(e, dict)]
    if isinstance(nn_raw, dict):
        if all(isinstance(v, list) for v in nn_raw.values()):
            entries: list[dict] = []
            for bid, rows in nn_raw.items():
                for item in rows:
                    if not isinstance(item, dict):
                        continue
                    entries.append({**item, "book_id": item.get("book_id") or bid})
            return entries
        nested = nn_raw.get("neighbors") or nn_raw.get("rows") or []
        if isinstance(nested, list):
            return [e for e in nested if isinstance(e, dict)]
    return []


def main() -> None:
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (WEB_DATA / "books").mkdir(exist_ok=True)
    (WEB_DATA / "corpus").mkdir(exist_ok=True)

    dim_names, dim_docs = load_fingerprint_dims()
    if not dim_names:
        raise SystemExit("No fingerprint.json found under outputs/books — cannot export.")

    clusters_raw = json.loads((OUT / "corpus" / "clusters.json").read_text())
    if isinstance(clusters_raw, list):
        clusters = {
            c["book_id"]: c["cluster"]
            for c in clusters_raw
            if isinstance(c, dict) and c.get("book_id") is not None
        }
    elif isinstance(clusters_raw, dict):
        clusters = {str(k): v for k, v in clusters_raw.items()}
    else:
        clusters = {}

    outliers_raw = json.loads((OUT / "corpus" / "outliers.json").read_text())
    duplicates = json.loads((OUT / "corpus" / "duplicates.json").read_text())
    nn_raw = json.loads((OUT / "corpus" / "nearest_neighbors.json").read_text())
    nn_entries = parse_neighbor_entries(nn_raw)

    outlier_ids: set[str] = set()
    if isinstance(outliers_raw, list):
        for o in outliers_raw:
            oid = o.get("book_id") if isinstance(o, dict) else o
            if oid:
                outlier_ids.add(str(oid))
    elif isinstance(outliers_raw, dict):
        for o in outliers_raw.get("outliers", outliers_raw.get("books", [])):
            oid = o.get("book_id") if isinstance(o, dict) else o
            if oid:
                outlier_ids.add(str(oid))

    books_index = []
    for book_dir in sorted((OUT / "books").iterdir()):
        if not book_dir.is_dir():
            continue
        bid = book_dir.name
        meta_path = book_dir / "metadata" / "book_metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        title, authors = clean_title_authors(
            nv(meta.get("title")), [nv(a) for a in (meta.get("authors") or [])]
        )
        desc = scrub_description(strip_html(nv(meta.get("description"))))

        fingerprint: dict[str, float | None] = {}
        fp_path = book_dir / "analysis" / "fingerprint.json"
        if fp_path.exists():
            fp_full = json.loads(fp_path.read_text())
            for d in fp_full.get("dimensions", []):
                fingerprint[d["dimension"]] = to_num(d.get("value"))

        arcs_slim = None
        arcs_path = book_dir / "analysis" / "arcs.json"
        if arcs_path.exists():
            arcs = json.loads(arcs_path.read_text())
            arcs_slim = {
                "shapes": arcs.get("shapes"),
                "summary": arcs.get("summary"),
                "templates": arcs.get("templates"),
                "binned": arcs.get("binned"),
                "arcs": arcs.get("arcs"),
            }

        cog = None
        cpath = book_dir / "analysis" / "cognitive_texture.json"
        if cpath.exists():
            cog = json.loads(cpath.read_text())

        cps = []
        cpp = book_dir / "analysis" / "change_points.parquet"
        if cpp.exists():
            cp = pd.read_parquet(cpp).copy()
            for col in ("importance", "strength", "position"):
                if col in cp.columns:
                    cp[col] = pd.to_numeric(cp[col], errors="coerce")
            sort_col = "importance" if "importance" in cp.columns else "strength"
            top = cp.sort_values(sort_col, ascending=False, na_position="last").head(12)
            for _, r in top.iterrows():
                signals = r["signals"] if "signals" in r else None
                if isinstance(signals, str):
                    try:
                        signals = json.loads(signals)
                    except Exception:
                        pass
                cps.append(
                    {
                        "position": to_num(r["position"]) if "position" in r else None,
                        "importance": to_num(r["importance"]) if "importance" in r else None,
                        "strength": to_num(r["strength"]) if "strength" in r else None,
                        "n_signals": int(r["n_signals"])
                        if "n_signals" in r and pd.notna(r["n_signals"])
                        else None,
                        "signals": signals.tolist() if hasattr(signals, "tolist") else signals,
                        # Explanations can embed book excerpts — omit from UI packs.
                        "explanation": None,
                    }
                )

        emotions = None
        ep = book_dir / "analysis" / "emotions_chapter.parquet"
        if ep.exists():
            emotions = json.loads(pd.read_parquet(ep).to_json(orient="records"))

        pacing = None
        pp = book_dir / "analysis" / "pacing_chapter.parquet"
        if pp.exists():
            pacing = json.loads(pd.read_parquet(pp).to_json(orient="records"))

        written = None
        wr = book_dir / "report" / "written_report.json"
        if wr.exists():
            written = scrub_written_report(json.loads(wr.read_text()))

        figs_dir = book_dir / "report" / "figures"
        figures = []
        if figs_dir.exists():
            figures = sorted(
                p.stem for p in figs_dir.glob("*.json") if p.stem not in ("index", "snippets")
            )

        sent = None
        sp = book_dir / "analysis" / "sentiment_trajectory.parquet"
        if sp.exists():
            sdf = pd.read_parquet(sp)
            step = max(1, len(sdf) // 200)
            slim = sdf.iloc[::step]
            cols = [c for c in ["position", "compound", "compound_smoothed", "pos", "neg"] if c in slim.columns]
            sent = json.loads(slim[cols].to_json(orient="records"))

        language = meta.get("detected_language")
        if not language:
            lang = meta.get("language")
            language = nv(lang) if isinstance(lang, dict) else lang

        book_pack = {
            "book_id": bid,
            "title": title,
            "authors": authors,
            "description": desc[:600],
            "n_chapters": meta.get("n_chapters"),
            "n_sentences": meta.get("n_sentences"),
            "n_paragraphs": meta.get("n_paragraphs"),
            "n_words": meta.get("n_words") or meta.get("word_count"),
            "language": language,
            "cluster": clusters.get(bid),
            "is_outlier": bid in outlier_ids,
            "fingerprint": fingerprint,
            "arcs": arcs_slim,
            "cognitive_texture": cog,
            "change_points": cps,
            "emotions_chapter": emotions,
            "pacing_chapter": pacing,
            "written_report": written,
            "figures": figures,
            "sentiment_slim": sent,
        }
        (WEB_DATA / "books" / f"{bid}.json").write_text(json.dumps(sanitize(book_pack), allow_nan=False))

        books_index.append(
            {
                "book_id": bid,
                "title": title,
                "authors": authors,
                "description": desc[:280],
                "n_chapters": meta.get("n_chapters"),
                "n_sentences": meta.get("n_sentences"),
                "n_words": meta.get("n_words") or meta.get("word_count"),
                "language": language,
                "cluster": clusters.get(bid),
                "is_outlier": bid in outlier_ids,
                "fingerprint": fingerprint,
                "figures": figures,
                "arc_shapes": (arcs_slim or {}).get("shapes"),
            }
        )
        print("packed", title)

    similarities: dict[str, dict] = {}
    sim_dir = OUT / "corpus" / "similarity_matrices"
    if sim_dir.exists():
        for p in sorted(sim_dir.glob("*.parquet")):
            loaded = load_similarity_matrix(p)
            if loaded:
                similarities[p.stem] = loaded

    comparisons_path = OUT / "corpus" / "book_comparisons.parquet"
    comparisons = pd.read_parquet(comparisons_path) if comparisons_path.exists() else pd.DataFrame()
    if not comparisons.empty and "resemblance_type" in comparisons.columns:
        for resemblance in sorted(set(map(str, comparisons["resemblance_type"]))):
            rebuilt = matrix_from_comparisons(comparisons, resemblance)
            existing = similarities.get(resemblance)
            # Prefer rebuilt when parquet matrices are missing or too small to be useful
            if rebuilt and (not existing or len(existing.get("ids", [])) < len(rebuilt["ids"])):
                similarities[resemblance] = rebuilt

    neighbors_by_book: dict[str, list] = {}
    for entry in nn_entries:
        rt = entry.get("resemblance_type", "composite")
        if rt != "composite":
            continue
        bid = entry.get("book_id")
        neighbor_id = entry.get("neighbor_book_id")
        if not bid or not neighbor_id:
            continue
        neighbors_by_book.setdefault(str(bid), []).append(
            {
                "neighbor_book_id": neighbor_id,
                "score": entry.get("composite_similarity") or entry.get("score"),
                "rank": entry.get("rank"),
                "explanation": entry.get("explanation"),
            }
        )
    for bid in neighbors_by_book:
        neighbors_by_book[bid] = sorted(neighbors_by_book[bid], key=lambda x: x.get("rank") or 99)[:5]

    neighbors_all: dict[str, dict] = {}
    for entry in nn_entries:
        bid = entry.get("book_id")
        neighbor_id = entry.get("neighbor_book_id")
        if not bid or not neighbor_id:
            continue
        rt = entry.get("resemblance_type", "composite")
        neighbors_all.setdefault(str(bid), {}).setdefault(rt, [])
        if len(neighbors_all[str(bid)][rt]) < 5:
            neighbors_all[str(bid)][rt].append(
                {
                    "neighbor_book_id": neighbor_id,
                    "score": entry.get("composite_similarity") or entry.get("score"),
                    "rank": entry.get("rank"),
                    "explanation": entry.get("explanation"),
                }
            )

    # Fall back to composite matrix when nearest_neighbors.json is empty/incomplete
    composite = similarities.get("composite")
    if composite and len(composite.get("ids", [])) >= 2:
        derived = neighbors_from_matrix(composite, limit=5)
        for bid, rows in derived.items():
            if not neighbors_by_book.get(bid):
                neighbors_by_book[bid] = rows
            neighbors_all.setdefault(bid, {}).setdefault("composite", rows)

    run = json.loads((OUT / "run_summary.json").read_text())
    corpus = {
        "n_books": len(books_index),
        "fingerprint_dimensions": dim_names,
        "fingerprint_docs": dim_docs,
        "books": books_index,
        "clusters": clusters,
        "outliers": [o for o in outlier_ids if o],
        "duplicates": duplicates,
        "neighbors": neighbors_by_book,
        "neighbors_by_type": neighbors_all,
        "run": {
            "run_id": run.get("run_id"),
            "device": run.get("device"),
            "n_books": run.get("n_books"),
            "n_failures": run.get("n_failures"),
            "duration_sec": run.get("duration_sec"),
        },
    }
    (WEB_DATA / "corpus" / "index.json").write_text(json.dumps(sanitize(corpus), allow_nan=False))
    (WEB_DATA / "corpus" / "similarities.json").write_text(json.dumps(sanitize(similarities), allow_nan=False))
    print(f"DONE {len(books_index)} books")


if __name__ == "__main__":
    main()
