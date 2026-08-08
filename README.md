# Book Analyzer

Local-first instrument for deep, evidence-grounded analysis of EPUB books.

It measures how a book **behaves** across sentences, paragraphs, chapters, and the full text — sentiment and emotion trajectories, pacing, topics, entities, stylistic fingerprints, change points — and compares patterns across a collection.

It is **not** primarily a summarizer, chatbot, recommender, or Q&A system. It does not invent plot, authorial intent, or literary quality scores.

## What it does

- Discovers EPUB files and reconstructs reading order / chapter structure
- Preserves a source layer and a normalized analysis layer
- Runs multi-level linguistic and structural measurements
- Writes machine-readable outputs (JSON, Parquet, optional DuckDB catalog)
- Builds interactive offline HTML reports per book and for the corpus
- Emits extraction-quality audits so silent text loss is hard to miss

## What it does not claim to do

- Prove what an author “intended”
- Judge whether writing is good or bad
- Replace reading the book
- Upload your books to a cloud API (operation is local; no paid APIs required)

## Installation

Python **3.10+** (3.11+ fine).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip

# Core: extract + mechanical + VADER sentiment + HTML reports (no torch)
pip install -e ".[dev]"

# Full NLP/ML stack (torch, transformers, spaCy, BERTopic, …) + tools
pip install -e ".[nlp,dev]"
# or: pip install -e ".[all]"
```

Report Jinja templates ship inside `book_analyzer/reporting/`. The repo-root
`templates/report` path is a symlink to those templates for editable checkouts
(Linux/macOS; on Windows you may need Developer Mode or skip the symlink).

### Model downloads

Heavy analyses (`pip install -e ".[nlp]"`) may download spaCy / Hugging Face
weights on first use into local caches.

Examples:

```bash
python -m spacy download en_core_web_sm
```

GPU is used when PyTorch detects CUDA/MPS; otherwise CPU is used. Ordinary analysis does **not** require a paid API key.

## Quick start

Place **your own** EPUB files in `epub_books/` at the repo root (the folder is
gitignored — never commit book binaries), then:

```bash
python analyze_books.py
```

or, after install:

```bash
book-analyzer analyze
book-analyzer          # same as analyze
```

Outputs land in `./outputs/` by default (also gitignored).

> **Copyright:** This software is MIT-licensed. Your EPUB files and extracted
> text are **not**. Only analyze books you have the right to use, and do not
> publish corpora or `outputs/` that contain in-copyright works.

## Interactive web UI

A React explorer for the analysis outputs lives in `web/`:

```bash
cd web
npm install
python scripts/export_data.py    # sync curated JSON from ../outputs/
python scripts/enrich_metrics.py # optional: fuller metric series
npm run dev
```

Then open http://localhost:5173 — library grid, similarity heatmap, per-book
arcs/fingerprints/reports, metrics gallery, and a compare view.

`web/public/data/` is generated and gitignored. Export only after analyzing
books you are willing to keep local.

## Input-folder behavior

If `--input` is omitted, the CLI searches the current working directory (and nearby parents) for:

1. `epub_books/`
2. `books/`
3. `epubs/`

It then discovers every `.epub` file recursively. One failed book does not stop the rest of the run.

## Command examples

```bash
# Auto-discover input, write to ./outputs
python analyze_books.py

# Explicit paths
book-analyzer analyze --input ./epub_books --output ./outputs

# Resume cached work / force reanalysis
book-analyzer analyze --resume
book-analyzer analyze --force

# Single book (stem, filename, or id fragment)
book-analyzer analyze --book MobyDick

# Rebuild HTML/written reports from saved artifacts
book-analyzer report --rebuild
book-analyzer report --rebuild --book some_book_id

# List EPUBs that would be analyzed
book-analyzer discover

# Inspect existing outputs for trust/quality issues (never recomputes analyses)
book-analyzer validate
book-analyzer validate --output ./outputs --book some_book_id
```

## Configuration

Optional YAML/TOML config via `--config` (pipeline modules validate keys such as device, batch sizes, smoothing, topic modeling, caching, and which analyses to run). CLI flags override config. Invalid configuration should fail clearly.

## Output structure

Illustrative layout (see `docs/schemas.md` for fields):

```text
outputs/
  run_manifest.json
  run_summary.json
  validation_summary.json        # written by `book-analyzer validate` / after every run
  catalog.duckdb                 # when catalog stage is enabled
  corpus/
    corpus_report.html
    book_index.html
    book_comparisons.parquet
    book_fingerprints.parquet
    figures/
  books/
    <book_id>/
      metadata/
      source/
      text/
      analysis/                  # parquet + findings.json, book_profile.json
      embeddings/
      quality/
        extraction_report.html
        extraction_report.json
      report/
        index.html               # interactive book report
        written_report.md
        figures/
        assets/plotly.min.js     # offline charts
```

## Report navigation

1. Open `outputs/corpus/corpus_report.html` for the searchable collection index.
2. Follow links into each book’s `report/index.html`.
3. Use each book’s extraction-quality page to inspect spine, boundaries, and begin/middle/end samples.
4. Charts load Plotly from a **local** `assets/plotly.min.js` when present (preferred for offline use). If missing, the page may fall back to a CDN and show a banner.

## Hardware notes

- **CPU**: Fully supported; slower for embeddings / topic models / large corpora.
- **GPU**: Supported when PyTorch sees a compatible device; batch sizes can be raised in config.
- Disk: embeddings and model caches can be large — see `.gitignore` for cache locations.

## Supported languages

Language is detected per book. Language-independent structural measurements always apply. English-oriented tools (e.g. VADER, some readability formulas) must be disabled or marked unavailable for unsupported languages rather than applied silently. Multilingual models may be used when configured.

## Limitations

- EPUB quality varies; TOC alone is not trusted — see extraction reports.
- Emotion/sentiment models have domain bias; treat trajectories as measurements.
- Topic models are unstable on very short chapters; short-chapter handling is explicit.
- Written reports are deterministic/evidence-grounded by default; optional local LLMs must not invent plot and must cite passage IDs.

## Troubleshooting

| Symptom | What to try |
|--------|-------------|
| “Could not auto-discover an EPUB folder” | Pass `--input PATH` or create `epub_books/` |
| Charts blank offline | Ensure `report/assets/plotly.min.js` exists (`pip install plotly`, then `book-analyzer report --rebuild`) |
| Unsure whether outputs are trustworthy | Run `book-analyzer validate` — it flags missing/corrupt artifacts, join failures, misaligned embeddings, and unavailable analyses without recomputing anything |
| Out of memory on embeddings | Lower batch size in config; use CPU-friendly models |
| Resume not skipping | Use matching config/models/schema; or `--force` to redo |

## Privacy

Books, extracted text, embeddings, and results stay on your machine. There is no telemetry. Any optional external integration must be off by default.

## Reproducibility

Each run records application version, schema version, configuration, timings, and (when available) model names/revisions and input hashes in `run_manifest.json`. Prefer inspecting manifests when comparing results across machines.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — data-flow (Mermaid)
- [`docs/schemas.md`](docs/schemas.md) — major output tables/fields
- [`docs/metrics.md`](docs/metrics.md) — pacing, cognitive texture, fingerprints

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check book_analyzer tests
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for PR expectations and
[`SECURITY.md`](SECURITY.md) for vulnerability reporting.

## License

MIT — see [`LICENSE`](LICENSE). The license covers this software only, not any
book content you analyze. Respect the copyright of your EPUB files; reports keep
evidence excerpts short by design, and the web export strips body excerpts.
