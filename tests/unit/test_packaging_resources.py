"""Packaging / resource path smoke tests."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_template_dir_from_package_loader() -> None:
    from book_analyzer.reporting._util import (
        STATIC_DIR,
        TEMPLATE_DIR,
        get_static_dir,
        get_template_dir,
    )

    template_dir = get_template_dir()
    assert template_dir.is_dir(), f"missing template dir: {template_dir}"
    assert TEMPLATE_DIR == template_dir
    for name in ("base.html", "book.html", "corpus.html", "extraction_quality.html"):
        path = template_dir / name
        assert path.is_file(), f"missing packaged template: {path}"

    static_dir = get_static_dir()
    assert static_dir.is_dir(), f"missing static dir: {static_dir}"
    assert STATIC_DIR == static_dir

    # plotly.min.js may be gitignored; ensure either the vendored file or the
    # plotly package can supply a real bundle for offline reports.
    vendored = static_dir / "plotly.min.js"
    if vendored.exists() and vendored.stat().st_size > 50_000:
        return
    pytest.importorskip("plotly")
    from plotly.offline import get_plotlyjs_path

    plotly_js = Path(get_plotlyjs_path())
    assert plotly_js.is_file() and plotly_js.stat().st_size > 50_000


def test_repo_templates_symlink_or_package() -> None:
    """Editable checkouts keep templates/report pointing at package templates."""
    from book_analyzer.reporting._util import REPO_ROOT, get_template_dir

    repo_templates = REPO_ROOT / "templates" / "report"
    if not repo_templates.exists():
        pytest.skip("No repo templates/ tree (installed package without checkout)")
    assert (repo_templates / "base.html").is_file()
    # Same files as the package loader (symlink or copy).
    assert (repo_templates / "base.html").resolve() == (get_template_dir() / "base.html").resolve()
