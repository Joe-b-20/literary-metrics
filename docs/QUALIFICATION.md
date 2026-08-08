# Qualification reproduction

This document describes how to reproduce the v0.1.0-era qualification process locally. It does **not** ship copyrighted EPUBs, generated output trees, or model caches.

## What is (and is not) in the repository

| Included | Not included (gitignored) |
|----------|---------------------------|
| Source, `config.yaml`, schemas (`docs/schemas.md`) | Real corpus under `epub_books/` |
| Synthetic fixtures under `tests/fixtures/epubs/` | `outputs/`, `outputs_qualification/` |
| Unit/integration tests for structure, comparison validity, construct validity, invariance, DuckDB query docs, cache acceptance | Hugging Face / spaCy model caches |
| Validation CLI (`book-analyzer validate`) | Extracted literary text / DuckDB catalogs |

Place your own rights-cleared EPUBs in `epub_books/` (see `epub_books/.gitkeep`).

## Environment

Use a Python environment with spaCy, sentence-transformers, and PyTorch (CUDA optional):

```bash
# example: conda env named book-analyzer
pip install -e ".[dev]"   # or your project install path
python -c "import sentence_transformers, spacy, torch; print(torch.cuda.is_available())"
```

Confirm `config.yaml` has `prefer_multilingual_embeddings: true` (default after qualification) so French and English share `paraphrase-multilingual-MiniLM-L12-v2`.

## Automated gates (no corpus required)

```bash
pytest tests/unit/test_stave_word_number_structure.py \
       tests/unit/test_embedding_policy.py \
       tests/unit/test_construct_validity.py \
       tests/unit/test_epub_invariance.py \
       tests/unit/test_catalog_query_docs.py \
       tests/unit/test_validation_summary.py -q

pytest tests/integration/test_acceptance.py -q
```

These cover Christmas Carol–style stave word numbers, multilingual embedding policy, construct-validity transforms, EPUB packaging invariance, documented DuckDB SQL against the real schema, and cache invalidation / readiness semantics.

## Full-corpus qualification (local EPUBs required)

```bash
# Fresh tree — never reuse a contaminated outputs directory
book-analyzer analyze \
  --input epub_books \
  --output outputs_qualification \
  --force \
  --config config.yaml

book-analyzer validate --output outputs_qualification
```

Inspect:

- `outputs_qualification/validation_summary.json` — readiness scopes, caveats, structure distribution
- `outputs_qualification/run_manifest.json` — models and per-book stage status
- Pairwise comparison validity metadata (status / coverage / language compatibility) under the corpus compare artifacts
- Generated HTML/React reports for spot checks

Record the git commit SHA you ran from (qualification runs at release used starting `01fc9fb…` and final `f5feaca…`).

## Trust / readiness

`trust_ready` is true only when overall readiness is `ready`. Prefer reading:

- `readiness`: `ready` | `ready_with_caveats` | `not_ready`
- per-scope caveats (`structure`, `language_support`, `corpus_comparison`, …)

Do not treat “pipeline exited 0” as proof that every book’s chapter topology is correct.

## Release tag

Tag `v0.1.0` points at commit `f5feaca686d663dbcfbdd55a2b27476c129c51b7` (qualification fixes through sanity-ratio allowance). Reproduce from that tag:

```bash
git checkout v0.1.0
```
