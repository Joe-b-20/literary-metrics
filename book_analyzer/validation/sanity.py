"""Corpus-scale mathematical/implementation sanity checks.

These look for impossible states (coverage > 1, cosine outside [-1, 1],
duplicate IDs, zero-variance fingerprints across many books, etc.). They do
**not** encode literary expectations such as “novels should have X dialogue.”
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from book_analyzer.persistence.io import read_parquet
from book_analyzer.persistence.paths import OutputLayout

logger = logging.getLogger(__name__)


def run_corpus_sanity(output_dir: Path | str | OutputLayout) -> dict[str, Any]:
    layout = (
        output_dir
        if isinstance(output_dir, OutputLayout)
        else OutputLayout(root=Path(output_dir).resolve())
    )
    anomalies: list[dict[str, Any]] = []
    book_ids = sorted(
        p.name for p in layout.books_dir.iterdir() if p.is_dir()
    ) if layout.books_dir.exists() else []

    fingerprints: list[np.ndarray] = []
    fingerprint_ids: list[str] = []

    for book_id in book_ids:
        analysis = layout.book_analysis_dir(book_id)
        text = layout.book_text_dir(book_id)
        quality = layout.book_quality_dir(book_id)

        sent_path = text / "sentences.parquet"
        if sent_path.exists():
            try:
                sent = read_parquet(sent_path)
                if sent is not None and "sentence_id" in sent.columns:
                    n_unique = sent["sentence_id"].nunique(dropna=True)
                    if n_unique != len(sent):
                        anomalies.append(
                            {
                                "book_id": book_id,
                                "code": "duplicate_sentence_ids",
                                "detail": f"{len(sent) - n_unique} duplicates",
                            }
                        )
            except Exception as exc:  # noqa: BLE001
                anomalies.append(
                    {"book_id": book_id, "code": "sentences_unreadable", "detail": str(exc)}
                )

        gate_path = quality / "extraction_report.json"
        if gate_path.exists():
            try:
                report = json.loads(gate_path.read_text(encoding="utf-8"))
                gate = report.get("structure_gate") or {}
                for key in (
                    "chapter_sentence_coverage_ratio",
                    "null_chapter_id_fraction",
                    "empty_chapter_rate",
                ):
                    val = gate.get(key)
                    if isinstance(val, (int, float)) and (val < -1e-9 or val > 1.0 + 1e-6):
                        anomalies.append(
                            {
                                "book_id": book_id,
                                "code": "structure_ratio_out_of_range",
                                "detail": f"{key}={val}",
                            }
                        )
                # chapter_vs_sentence_char_ratio can exceed 1.0 slightly because
                # chapter bodies include headings/titles not present as sentences.
                cvs = gate.get("chapter_vs_sentence_char_ratio")
                if isinstance(cvs, (int, float)) and (cvs < -1e-9 or cvs > 1.15):
                    anomalies.append(
                        {
                            "book_id": book_id,
                            "code": "structure_ratio_out_of_range",
                            "detail": f"chapter_vs_sentence_char_ratio={cvs}",
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                anomalies.append(
                    {"book_id": book_id, "code": "extraction_report_unreadable", "detail": str(exc)}
                )

        dlg = analysis / "dialogue_book.parquet"
        if dlg.exists():
            try:
                frame = read_parquet(dlg)
                if frame is not None and not frame.empty and "dialogue_word_proportion" in frame.columns:
                    ratio = float(frame.iloc[0]["dialogue_word_proportion"])
                    if ratio < -1e-9 or ratio > 1.0 + 1e-6:
                        anomalies.append(
                            {
                                "book_id": book_id,
                                "code": "dialogue_ratio_out_of_range",
                                "detail": str(ratio),
                            }
                        )
            except Exception:  # noqa: BLE001
                pass

        fp_path = analysis / "fingerprint.json"
        if fp_path.exists():
            try:
                fp = json.loads(fp_path.read_text(encoding="utf-8"))
                dims = fp.get("dimensions") or []
                vals = []
                for d in dims:
                    if not isinstance(d, dict):
                        continue
                    v = d.get("value")
                    if v is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(fv):
                        vals.append(fv)
                if vals:
                    fingerprints.append(np.asarray(vals, dtype=np.float64))
                    fingerprint_ids.append(book_id)
            except Exception:  # noqa: BLE001
                pass

    # Identical fingerprints across many books → suspicious.
    if len(fingerprints) >= 5:
        # Compare truncated to shared width.
        width = min(v.size for v in fingerprints)
        mat = np.vstack([v[:width] for v in fingerprints])
        # Pairwise exact equality (within tiny tol).
        identical_pairs = 0
        for i in range(len(mat)):
            for j in range(i + 1, len(mat)):
                if np.allclose(mat[i], mat[j], rtol=0, atol=1e-12):
                    identical_pairs += 1
                    anomalies.append(
                        {
                            "book_id": fingerprint_ids[i],
                            "code": "identical_fingerprint",
                            "detail": f"matches {fingerprint_ids[j]}",
                        }
                    )
        # Zero-variance columns across corpus.
        with np.errstate(invalid="ignore"):
            col_std = np.nanstd(mat, axis=0)
        zero_var = int(np.sum(col_std < 1e-12))
        if zero_var == width and width > 0:
            anomalies.append(
                {
                    "book_id": None,
                    "code": "all_fingerprint_dims_zero_variance",
                    "detail": f"n_books={len(fingerprints)} width={width}",
                }
            )

    # Similarity matrices cosine range.
    corpus = layout.corpus_dir
    for axis in ("semantic", "stylistic", "lexical", "composite"):
        path = corpus / f"similarity_{axis}.parquet"
        if not path.exists():
            # Some runs store nested JSON only — skip.
            continue
        try:
            mat = read_parquet(path)
            if mat is None or mat.empty:
                continue
            arr = mat.select_dtypes(include=["number"]).to_numpy(dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if finite.size and (finite.min() < -1.01 or finite.max() > 1.01):
                anomalies.append(
                    {
                        "book_id": None,
                        "code": "similarity_out_of_range",
                        "detail": f"{axis} min={finite.min()} max={finite.max()}",
                    }
                )
        except Exception:  # noqa: BLE001
            pass

    cmp_path = corpus / "book_comparisons.parquet"
    if cmp_path.exists():
        try:
            cmp = read_parquet(cmp_path)
            if cmp is not None and not cmp.empty and "score" in cmp.columns:
                scores = pd.to_numeric(cmp["score"], errors="coerce")
                bad = scores[np.isfinite(scores) & ((scores < -1.01) | (scores > 1.01))]
                if len(bad):
                    anomalies.append(
                        {
                            "book_id": None,
                            "code": "comparison_score_out_of_range",
                            "detail": f"n={len(bad)} example={float(bad.iloc[0])}",
                        }
                    )
        except Exception:  # noqa: BLE001
            pass

    return {
        "n_books_scanned": len(book_ids),
        "n_anomalies": len(anomalies),
        "anomalies": anomalies[:200],
        "ok": len(anomalies) == 0,
    }
