"""Invariance tests: packaging/formatting accidents must not change the book.

Synthetic EPUB variants only — no copyrighted text.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from book_analyzer.analysis.lexical import analyze_lexical
from book_analyzer.analysis.mechanical import analyze_mechanical
from book_analyzer.epub.extractor import extract_book


def _epub_bytes(
    *,
    bodies: list[tuple[str, str]],
    nav: list[tuple[str, str]] | None = None,
    inline_wrap: bool = False,
    extra_whitespace: bool = False,
) -> bytes:
    """Build a minimal EPUB2 in-memory.

    ``bodies`` is a list of (href, xhtml_fragment_body_inner_html).
    """
    buf = io.BytesIO()
    manifest_items = ['<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>']
    spine_refs = []
    for i, (href, _) in enumerate(bodies):
        mid = f"doc{i}"
        manifest_items.append(
            f'<item id="{mid}" href="{href}" media-type="application/xhtml+xml"/>'
        )
        spine_refs.append(f'<itemref idref="{mid}"/>')

    opf = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="uid" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Invariant Fixture</dc:title>
    <dc:language>en</dc:language>
    <dc:identifier id="uid">inv-001</dc:identifier>
  </metadata>
  <manifest>{"".join(manifest_items)}</manifest>
  <spine toc="ncx">{"".join(spine_refs)}</spine>
</package>'''

    if nav is None:
        nav = [(f"Chapter {i+1}", f"{href}#c{i+1}") for i, (href, _) in enumerate(bodies)]
    nav_xml = []
    for order, (label, src) in enumerate(nav, start=1):
        nav_xml.append(
            f'<navPoint id="n{order}" playOrder="{order}">'
            f"<navLabel><text>{label}</text></navLabel>"
            f'<content src="{src}"/></navPoint>'
        )
    ncx = f'''<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="inv-001"/></head>
  <docTitle><text>Invariant Fixture</text></docTitle>
  <navMap>{"".join(nav_xml)}</navMap>
</ncx>'''
    container = '''<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>'''

    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", container)
        z.writestr("OEBPS/content.opf", opf)
        z.writestr("OEBPS/toc.ncx", ncx)
        for href, inner in bodies:
            if inline_wrap:
                inner = (
                    inner.replace("harbor", "<em>harbor</em>")
                    .replace("lantern", "<strong>lantern</strong>")
                    .replace("morning", "<span>morning</span>")
                )
            if extra_whitespace:
                inner = inner.replace(">", ">\n\n    ").replace("</", "\n  </")
            doc = (
                '<?xml version="1.0" encoding="utf-8"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>x</title></head>'
                f"<body>{inner}</body></html>"
            )
            z.writestr(f"OEBPS/{href}", doc)
    return buf.getvalue()


def _write_epub(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _analysis_text(book) -> str:
    parts = [
        (s.text_normalized or s.text_preserved or "")
        for s in book.sentences
        if s.included_in_analysis
    ]
    return " ".join(p.strip() for p in parts if p.strip())


def test_whitespace_and_inline_markup_invariance(tmp_path: Path) -> None:
    prose = (
        "<h1 id=\"c1\">Chapter 1</h1>"
        "<p>The harbor lantern glowed in the morning mist beside the quiet pier.</p>"
        "<p>Gulls drifted above the wooden boats near the market stalls.</p>"
    )
    a = _write_epub(
        tmp_path,
        "plain.epub",
        _epub_bytes(bodies=[("a.xhtml", prose)]),
    )
    b = _write_epub(
        tmp_path,
        "markup.epub",
        _epub_bytes(bodies=[("a.xhtml", prose)], inline_wrap=True, extra_whitespace=True),
    )
    book_a = extract_book(a).book
    book_b = extract_book(b).book
    text_a = _analysis_text(book_a)
    text_b = _analysis_text(book_b)
    # Markup/whitespace must not alter the literary token stream materially.
    assert "harbor" in text_a and "harbor" in text_b
    assert "<em>" not in text_b
    words_a = text_a.split()
    words_b = text_b.split()
    assert abs(len(words_a) - len(words_b)) <= 2

    units_a = [{"text": s.text_normalized or s.text_preserved, "sentence_id": s.sentence_id} for s in book_a.sentences if s.included_in_analysis]
    units_b = [{"text": s.text_normalized or s.text_preserved, "sentence_id": s.sentence_id} for s in book_b.sentences if s.included_in_analysis]
    mech_a = analyze_mechanical(units_a)
    mech_b = analyze_mechanical(units_b)
    assert abs(float(mech_a["sentence"]["n_words"].sum()) - float(mech_b["sentence"]["n_words"].sum())) <= 2
    lex_a = analyze_lexical(units_a)
    lex_b = analyze_lexical(units_b)
    assert abs(float(lex_a["diversity"].iloc[0]["ttr"]) - float(lex_b["diversity"].iloc[0]["ttr"])) < 0.05


def test_file_splitting_invariance(tmp_path: Path) -> None:
    alpha = "<p>Alpha sentence about the river road and the stone bridge. " * 8 + "</p>"
    beta = "<p>Beta sentence about the orchard wall and the evening bell. " * 8 + "</p>"
    one_file = f'<h1 id="c1">Chapter 1</h1>{alpha}<h1 id="c2">Chapter 2</h1>{beta}'
    split = [
        ("c1.xhtml", f'<h1 id="c1">Chapter 1</h1>{alpha}'),
        ("c2.xhtml", f'<h1 id="c2">Chapter 2</h1>{beta}'),
    ]
    a = _write_epub(tmp_path, "one.epub", _epub_bytes(bodies=[("all.xhtml", one_file)]))
    b = _write_epub(
        tmp_path,
        "split.epub",
        _epub_bytes(
            bodies=split,
            nav=[("Chapter 1", "c1.xhtml#c1"), ("Chapter 2", "c2.xhtml#c2")],
        ),
    )
    book_a = extract_book(a).book
    book_b = extract_book(b).book
    assert len(book_a.chapters) == len(book_b.chapters) == 2
    text_a = _analysis_text(book_a)
    text_b = _analysis_text(book_b)
    for token in ("Alpha", "Beta", "river", "orchard"):
        assert token in text_a and token in text_b
    assert abs(len(text_a.split()) - len(text_b.split())) <= 4


def test_toc_absence_with_body_headings_compatible(tmp_path: Path) -> None:
    body = (
        '<h1 id="c1">Chapter 1</h1>'
        + ("<p>The lantern keeper trimmed the wick before midnight on the hill.</p>" * 8)
        + '<h1 id="c2">Chapter 2</h1>'
        + ("<p>Down the hill the bakers argued about flour prices that morning.</p>" * 8)
    )
    with_toc = _write_epub(
        tmp_path,
        "with_toc.epub",
        _epub_bytes(
            bodies=[("b.xhtml", body)],
            nav=[("Chapter 1", "b.xhtml#c1"), ("Chapter 2", "b.xhtml#c2")],
        ),
    )
    # Nav points that do not look like chapters → body headings must carry structure.
    no_toc = _write_epub(
        tmp_path,
        "no_toc.epub",
        _epub_bytes(
            bodies=[("b.xhtml", body)],
            nav=[("Start", "b.xhtml")],
        ),
    )
    book_toc = extract_book(with_toc).book
    book_body = extract_book(no_toc).book
    titles_toc = [(c.title or "") for c in book_toc.chapters]
    titles_body = [(c.title or "") for c in book_body.chapters]
    assert len(book_toc.chapters) == 2
    assert len(book_body.chapters) == 2
    assert any("Chapter 1" in t for t in titles_toc)
    assert any("Chapter 1" in t for t in titles_body)
