# Architecture

Book Analyzer is a modular, local-first pipeline: EPUB discovery → structural reconstruction → multi-level analysis → persistence → reporting.

## Module map

| Area | Package / role |
|------|----------------|
| CLI | `book_analyzer.cli` |
| Discovery | input folder + recursive `.epub` find |
| EPUB / structure | `book_analyzer.epub`, `book_analyzer.text` |
| Analysis families | `book_analyzer.analysis` (lexical, syntax, sentiment, emotion, topics, entities, pacing, …) |
| Corpus comparison | `book_analyzer.corpus` |
| Persistence / catalog | `book_analyzer.persistence` |
| Orchestration | `book_analyzer.pipeline` |
| Reporting | `book_analyzer.reporting` (written, figures, HTML, extraction quality) |
| Templates | `templates/report/*.html` |

Reporting APIs accept **dicts / DataFrames of findings** so analysis stages can be wired incrementally:

- `generate_written_report(findings, metadata=..., tables=...)`
- `generate_book_figures(findings, tables=...)`
- `write_book_html_report(...)`, `write_corpus_html_report(...)`
- `write_extraction_quality_report(...)`
- `rebuild_reports_from_outputs(outputs_dir)`

## Data flow

```mermaid
flowchart TD
  A[EPUB folder<br/>epub_books / books / epubs] --> B[Discovery<br/>recursive .epub + hashing]
  B --> C[EPUB parse<br/>OPF spine / nav / HTML]
  C --> D[Structural reconstruction<br/>sections + chapter boundaries]
  D --> E1[Source-preservation layer]
  D --> E2[Normalized analysis layer]
  E1 --> F[Segmentation<br/>paragraphs + sentences + stable IDs]
  E2 --> F
  F --> G[Analysis families]
  G --> G1[Mechanical / lexical / POS / syntax]
  G --> G2[Sentiment / emotion / readability]
  G --> G3[Embeddings / topics / entities]
  G --> G4[Dialogue / pacing / rhythm]
  G --> G5[Motifs / change points / fingerprints]
  G1 --> H[Per-book persistence<br/>Parquet / JSON / embeddings]
  G2 --> H
  G3 --> H
  G4 --> H
  G5 --> H
  H --> I[Corpus comparison<br/>similarity / clusters / neighbors]
  H --> J[DuckDB / SQLite catalog]
  H --> K[Extraction quality report]
  H --> L[Written report<br/>deterministic evidence synthesis]
  H --> M[Plotly figures<br/>raw + smoothed]
  I --> N[Corpus HTML]
  L --> O[Book HTML report]
  M --> O
  K --> O
  O --> N
  B --> P[run_manifest.json + run_summary.json]
  H --> P
```

## Reporting path (detail)

```mermaid
flowchart LR
  F[findings.json + parquet tables] --> W[written.py]
  F --> V[figures.py]
  F --> Q[extraction_quality.py]
  W --> H[book_html.py + Jinja book.html]
  V --> H
  Q --> H
  H --> C[corpus_html.py + corpus.html]
  F --> C
```

## Design constraints

1. **Text integrity** — never silently drop/reorder source text; exclusions are recorded.
2. **Evidence before interpretation** — reports cite metrics and passage IDs; cautious language.
3. **No paid APIs** — local models only; LLM report polish is optional with deterministic fallback.
4. **Resumability** — `--resume` / `--force` / `--book` operate on cached artifacts.
5. **Offline HTML** — prefer embedded/local `plotly.min.js`; CDN only as fallback with a visible note.
