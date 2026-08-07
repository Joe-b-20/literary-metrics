# Book Analyzer Web UI

Interactive React explorer for pipeline outputs in `../outputs`.

## Setup

```bash
cd web
npm install
python scripts/export_data.py    # build public/data/ from ../outputs
python scripts/enrich_metrics.py # optional: fuller metric series
npm run dev
```

Open http://localhost:5173

`public/data/` is **gitignored** (generated locally). A fresh clone has an empty
gallery until you run an analysis into `../outputs` and export.

## Views

- **Library** — searchable corpus grid, cluster filters, similarity heatmap
- **Book** — narrative arcs, fingerprint radar, chapter emotions/pacing, change points, written report
- **Compare** — overlay fingerprints and sentiment arcs for up to 3 books

Every panel has a **What is this?** dropdown with plain-language meaning and how the measurement was produced.

Charts use **Recharts** (no Plotly).

## Notes

- Curated JSON packs live in `public/data/` after export
- Full Plotly figure JSON is served from `../outputs` via the Vite `serve-outputs` plugin (dev + preview)
- Do not commit exported gallery data that came from copyrighted books
