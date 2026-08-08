# Output schemas

Schema version: **1.0.0** (`book_analyzer.__schema_version__`).

Identifiers are stable strings such as `{book_id}`, `{book_id}__ch_0001`, `{book_id}__sec_0001__p_00001__s_001`. See `book_analyzer.models.identifiers`.

## Run-level

### `outputs/run_manifest.json`

| Field | Type | Description |
|-------|------|-------------|
| `run_id` | string | Unique run id |
| `application_version` | string | Package version |
| `schema_version` | string | Output schema version |
| `started_at` / `finished_at` | string | ISO timestamps when recorded |
| `config` | object | Resolved configuration |
| `device` | string | cpu / cuda / mps |
| `models` | object | Model names, revisions, hashes when available |
| `books` | array | Per-book status entries |
| `warnings` / `failures` | array | Structured failure records |

### `outputs/run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `n_total` | int | EPUBs considered |
| `n_succeeded` | int | Completed analyses |
| `n_failed` | int | Failed books |
| `n_skipped` | int | Resume skips |
| `output_dir` | string | Absolute/relative output root |

## Per-book metadata

### `books/<book_id>/metadata/book_metadata.json`

| Field | Type | Description |
|-------|------|-------------|
| `book_id` | string | Stable id |
| `title` | string | Title |
| `author` / `creator` | string or array | Creator(s) |
| `language` / `detected_language` | string | Declared / detected |
| `source_path` | string | EPUB path |
| `source_hash` | string | Content hash |
| `word_count` / `n_words` | int | Length |
| `n_chapters` | int | Reconstructed chapters |
| `status` | string | processing status |

### `books/<book_id>/metadata/source_manifest.json` / `model_manifest.json`

Provenance for spine inputs and model revisions used for that book.

## Source & text layers

| Artifact | Format | Role |
|----------|--------|------|
| `source/spine.json` | JSON | Spine order |
| `source/navigation.json` | JSON | NCX / nav document summary |
| `source/raw_sections.jsonl` | JSONL | Preservation-layer sections |
| `source/source_map.parquet` | Parquet | Maps analysis units → source offsets |
| `text/preserved_book.txt` | text | Faithful extract |
| `text/normalized_book.txt` | text | Analysis-normalized text |
| `text/sections.parquet` | Parquet | Section table |
| `text/chapters.parquet` | Parquet | Chapter table |
| `text/paragraphs.parquet` | Parquet | Paragraphs |
| `text/sentences.parquet` | Parquet | Sentences |
| `text/excluded_segments.jsonl` | JSONL | Excluded / classified material |

### Common text-unit columns

| Column | Description |
|--------|-------------|
| `book_id` | Parent book |
| `section_id` / `chapter_id` / `paragraph_id` / `sentence_id` | Stable ids |
| `text` | Unit text |
| `n_chars` / `n_tokens` / `n_words` | Lengths |
| `position` / `norm_pos` | Absolute / normalized book position in \[0, 1\] |
| `source_href` / `source_offset` | Provenance when available |

## Analysis tables (`analysis/*.parquet`)

| Table | Typical fields |
|-------|----------------|
| `mechanical.parquet` | sentence/paragraph lengths, punctuation rates |
| `lexical.parquet` | TTR, MTLD, hapax ratio, type counts |
| `readability.parquet` | textstat / surface complexity scores |
| `pos.parquet` | POS distributions / pronoun rates |
| `syntax.parquet` | dependency depth, clause density, syntactic complexity |
| `sentiment.parquet` | `compound` / polarity + ids + position |
| `emotions.parquet` | per-label scores + optional `volatility` / `entropy` |
| `entities.parquet` | entity name, type, counts, example spans |
| `dialogue.parquet` | `dialogue_density`, quote markers |
| `topics.parquet` | topic id/label, weights, chapter linkage |
| `pacing.parquet` | `pacing_score` + `*_component` columns |
| `structural_rhythm.parquet` | cycle / dense-sparse markers |
| `change_points.parquet` | `position`, `score`, `signals` / `metrics`, passage ids |
| `chapter_summaries.parquet` | chapter-level aggregates |

### `analysis/findings.json`

Structured narrative inputs for reporting (not a substitute for tables):

- `metadata`, `book_profile`, `emotional_arcs`
- `cross_signal_findings`, `distinctive_features`
- `evidence_passages` (short excerpts + `passage_id` + `metric`)
- `motifs`, `entity_cooccurrence`, `chapter_similarity`
- `stylistic_fingerprint`, `limitations`, `warnings`, `disabled_analyses`

### `analysis/book_profile.json`

Book-level aggregates and fingerprint dimensions.

### `analysis/motifs.json`

Motif id, terms, supporting passages, intervals, confidence, recurrence kind.

## Embeddings

| Artifact | Description |
|----------|-------------|
| `embeddings/sentence_embeddings.*` | Dense vectors aligned to sentence ids |
| `embeddings/paragraph_embeddings.*` | Paragraph vectors |
| `embeddings/chapter_embeddings.*` | Chapter vectors |
| `embeddings/book_embedding.*` | Single book vector |
| `embeddings/embedding_index.parquet` | id ↔ row / file offsets |

## Quality

### `quality/extraction_report.json` / `.html`

Documented by `build_extraction_quality_payload`:

| Field | Description |
|-------|-------------|
| `spine` | Spine items in order |
| `navigation` | Nav/NCX summary |
| `reconstructed_sections` | Section list |
| `chapter_boundaries` | Boundary decisions + reasons |
| `samples.begin/middle/end` | Short inspection excerpts |
| `checks.*` | empty/suspicious, duplicates, excluded, anchors, encoding, length checks |
| `warnings` | Top-level warnings |
| `overall_confidence` | high / medium / low or numeric |

## Reports

| Artifact | Description |
|----------|-------------|
| `report/index.html` | Interactive book report |
| `report/written_report.md` / `.json` | §27 sections |
| `report/figures/*.html` / `.json` | Plotly charts |
| `report/assets/plotly.min.js` | Offline Plotly bundle |

## Corpus

| Artifact | Description |
|----------|-------------|
| `corpus/corpus_report.html` | Collection HTML |
| `corpus/book_index.html` | Alias / index entry |
| `corpus/book_comparisons.parquet` | Pairwise scores (`book_a`, `book_b`, `resemblance_type`, `score`, `weighted_score`) |
| `corpus/book_fingerprints.parquet` | One row per book × raw fingerprint dims (`fp_<dimension name>`), name-aligned |
| `corpus/fingerprint_normalized.parquet` | One row per book × corpus-z-scored fingerprint dims (`fp_<dimension name>`); used for the stylistic axis, NaN where unavailable |
| `corpus/corpus_topics.json` | Shared corpus-level topic catalog: `id`, `label`, `terms`, `size`, `representative_ids` |
| `corpus/topic_histograms.parquet` | Book × shared-topic share columns (`book_id`, `topic_<id>`, …); same dimensionality for every book |
| `corpus/topic_comparisons.parquet` | Real book-vs-book topic overlap (Bhattacharyya coefficient) derived from `topic_histograms.parquet` |
| `corpus/corpus_topic_model_meta.json` | Backend, n_topics, n_docs, per-book sampling counts, sampling strategy, limitations |
| `corpus/compare_meta.json` | Compare-stage meta: `axis_availability` (pairs available per resemblance axis), fingerprint normalization notes |
| `corpus/clusters.json` | Cluster membership |
| `corpus/outliers.json` | Flagged books |
| `corpus/nearest_neighbors.json` | Neighbor lists per book |

## Catalog (`catalog.duckdb`)

Queryable tables mirroring parquet/JSON identifiers. DDL lives in
`book_analyzer.corpus.catalog`. Metric values are stored **long-form** in
`sentence_metrics(sentence_id, book_id, metric, value)` — there is no wide
`compound` column on that table. Use `metric = 'compound'` (or another
numeric column name melted from analysis parquet).

Executable copies of every example below live in
`tests/unit/test_catalog_query_docs.py`.

### Most negative passages (by sentiment compound)

```sql
SELECT s.book_id, s.sentence_id, s.chapter_id, s.text, m.value AS compound
FROM sentence_metrics m
JOIN sentences s ON s.sentence_id = m.sentence_id
WHERE m.metric IN ('compound', 'sentiment_compound', 'vader_compound')
  AND m.value <= -0.6
ORDER BY m.value ASC
LIMIT 100;
```

### Highest emotional entropy

```sql
SELECT s.book_id, s.sentence_id, s.text, m.value AS emotion_entropy
FROM sentence_metrics m
JOIN sentences s ON s.sentence_id = m.sentence_id
WHERE m.metric IN ('entropy', 'emotion_entropy')
ORDER BY m.value DESC NULLS LAST
LIMIT 100;
```

### Pacing extremes

```sql
SELECT s.book_id, s.sentence_id, s.text, m.value AS pacing_score
FROM sentence_metrics m
JOIN sentences s ON s.sentence_id = m.sentence_id
WHERE m.metric = 'pacing_score'
ORDER BY m.value DESC NULLS LAST
LIMIT 50;
```

### Change points

```sql
SELECT book_id, change_point_id, signal, position, chapter_id, score, kind
FROM change_points
ORDER BY book_id, position
LIMIT 200;
```

### Entity mentions

```sql
SELECT e.book_id, e.sentence_id, e.text AS entity, e.label, s.text AS sentence
FROM entities e
LEFT JOIN sentences s ON s.sentence_id = e.sentence_id
WHERE lower(e.text) LIKE lower('%scrooge%')
   OR lower(coalesce(e.normalized, '')) LIKE lower('%scrooge%')
LIMIT 200;
```

### Topic passages

```sql
SELECT t.book_id, t.unit_id, t.topic_id, t.probability, t.status, s.text, s.chapter_id
FROM topics t
LEFT JOIN sentences s ON s.sentence_id = t.unit_id
WHERE t.topic_id = 0 AND t.status = 'assigned'
ORDER BY t.probability DESC NULLS LAST
LIMIT 200;
```

### Motif occurrences

```sql
SELECT motif_id, book_id, kind, label, occurrence_id, sentence_id, chapter_id, position, score
FROM motifs
ORDER BY book_id, motif_id
LIMIT 200;
```

### Nearest-neighbor books (stylistic / composite)

```sql
SELECT book_a, book_b, resemblance_type, weighted_score, explanation
FROM book_comparisons
WHERE resemblance_type IN ('stylistic', 'composite')
  AND (book_a = 'some_book_id' OR book_b = 'some_book_id')
ORDER BY weighted_score DESC NULLS LAST
LIMIT 10;
```
