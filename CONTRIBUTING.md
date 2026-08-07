# Contributing

Thanks for your interest in Book Analyzer.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

For the React explorer:

```bash
cd web
npm install
npm run lint
npm run build
```

## Guidelines

- Prefer small, focused pull requests.
- Keep the tool **local-first**: no new network/telemetry defaults.
- Do not commit EPUBs, `outputs/`, model caches, or generated `web/public/data/`.
- Synthetic fixtures under `tests/fixtures/epubs/` are the right place for
  reproducible EPUB edge cases.
- Match existing style (`ruff` for Python; ESLint for the web app).

## License

By contributing you agree that your contributions are licensed under the MIT
License (see `LICENSE`).
