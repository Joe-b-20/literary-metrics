"""Generate synthetic EPUB fixtures covering structural edge cases.

Usage
-----
::

    python -m tests.fixtures.make_epubs
    python -m tests.fixtures.make_epubs --out /tmp/epub_fixtures

Fixtures produced
-----------------
* ``normal_chapters.epub`` – conventional numbered chapters with TOC
* ``missing_toc.epub`` – chapters with headings but no NCX/nav TOC
* ``chapter_split_files.epub`` – one chapter spanning multiple XHTML files
* ``multi_chapter_file.epub`` – several chapters inside a single XHTML file
* ``dialogue.epub`` – dialogue-heavy prose
* ``poetry.epub`` – verse with meaningful line breaks
* ``malformed_html.epub`` – recoverable broken markup
* ``unicode_punctuation.epub`` – curly quotes, dashes, ellipsis, accents
* ``empty_spine.epub`` – package with an empty spine
* ``no_chapters.epub`` – continuous prose without chapter structure
* ``toc_stubs_boilerplate.epub`` – TOC stub headings + real chapters + ads
* ``nav_titled_chapters.epub`` – chapters identified only via NCX titles
* ``epub3_nav.epub`` – EPUB 3 nav document (toc/landmarks/page-list), no NCX
* ``nested_directories.epub`` – non-flat layout with duplicate basenames
* ``percent_encoded_hrefs.epub`` – ``%20`` hrefs pointing at spaced filenames
* ``latin1_encoding.epub`` – ISO-8859-1 declared and encoded XHTML
* ``nonlinear_spine.epub`` – spine itemref with ``linear="no"``
* ``font_obfuscation_only.epub`` – encryption.xml covering only a font
* ``anchor_chapters.epub`` – single file split via anchor (``#id``) targets
* ``anchor_only.epub`` – anchor split with no in-body headings (nav titles only)
* ``opf_at_root.epub`` – package document at the ZIP root, no OEBPS folder
* ``chapter_with_gutenberg_license.epub`` – last chapter shares a file with PG license
* ``contents_nav_on_body.epub`` – Contents nav point on a body-rich first chapter file
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

FIXTURE_NAMES = [
    "normal_chapters",
    "missing_toc",
    "chapter_split_files",
    "multi_chapter_file",
    "dialogue",
    "poetry",
    "malformed_html",
    "unicode_punctuation",
    "empty_spine",
    "no_chapters",
    "toc_stubs_boilerplate",
    "nav_titled_chapters",
    "epub3_nav",
    "nested_directories",
    "percent_encoded_hrefs",
    "latin1_encoding",
    "nonlinear_spine",
    "font_obfuscation_only",
    "anchor_chapters",
    "anchor_only",
    "opf_at_root",
    "chapter_with_gutenberg_license",
    "contents_nav_on_body",
]


def _container_xml(opf_path: str = "OEBPS/content.opf") -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="{opf_path}" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
""".encode()


def _xhtml(body: str, *, title: str = "Chapter") -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>{title}</title></head>
<body>
{body}
</body>
</html>
""".encode()


def _opf(
    *,
    title: str,
    creator: str,
    manifest_items: list[tuple[str, str, str, str]],
    spine_idrefs: list[str],
    ncx_id: str | None = "ncx",
    version: str = "2.0",
    nonlinear_idrefs: list[str] | None = None,
) -> bytes:
    """Build a minimal OPF package document.

    manifest_items: list of (id, href, media_type, properties)
    nonlinear_idrefs: spine idrefs that should get ``linear="no"``
    """
    manifest_xml = []
    for item_id, href, media_type, props in manifest_items:
        prop_attr = f' properties="{props}"' if props else ""
        manifest_xml.append(
            f'    <item id="{item_id}" href="{href}" media-type="{media_type}"{prop_attr}/>'
        )
    nonlinear = set(nonlinear_idrefs or [])
    spine_xml = "\n".join(
        f'    <itemref idref="{i}"' + (' linear="no"' if i in nonlinear else "") + "/>"
        for i in spine_idrefs
    )
    toc_attr = f' toc="{ncx_id}"' if ncx_id else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" unique-identifier="bookid" version="{version}">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">
    <dc:title>{title}</dc:title>
    <dc:creator>{creator}</dc:creator>
    <dc:language>en</dc:language>
    <dc:identifier id="bookid">urn:book-analyzer:fixture:{title}</dc:identifier>
  </metadata>
  <manifest>
{chr(10).join(manifest_xml)}
  </manifest>
  <spine{toc_attr}>
{spine_xml}
  </spine>
</package>
""".encode()


def _ncx(title: str, points: list[tuple[str, str, int]]) -> bytes:
    """points: (label, src, play_order)"""
    nav = []
    for i, (label, src, order) in enumerate(points, start=1):
        nav.append(
            f"""    <navPoint id="navPoint-{i}" playOrder="{order}">
      <navLabel><text>{label}</text></navLabel>
      <content src="{src}"/>
    </navPoint>"""
        )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head>
    <meta name="dtb:uid" content="urn:book-analyzer:fixture:{title}"/>
  </head>
  <docTitle><text>{title}</text></docTitle>
  <navMap>
{chr(10).join(nav)}
  </navMap>
</ncx>
""".encode()


def _nav_xhtml(
    toc_items: list[tuple[str, str]],
    *,
    landmark_items: list[tuple[str, str]] | None = None,
    pagelist_items: list[tuple[str, str]] | None = None,
    title: str = "Table of Contents",
) -> bytes:
    """Build an EPUB 3 nav document with toc + optional landmarks/page-list."""

    def _li(label: str, href: str) -> str:
        return f'      <li><a href="{href}">{label}</a></li>'

    sections = [
        "  <nav epub:type=\"toc\" id=\"toc\">\n"
        f"    <h1>{title}</h1>\n"
        "    <ol>\n" + "\n".join(_li(label, href) for label, href in toc_items) + "\n    </ol>\n  </nav>"
    ]
    if landmark_items:
        sections.append(
            "  <nav epub:type=\"landmarks\" id=\"landmarks\">\n"
            "    <h1>Landmarks</h1>\n"
            "    <ol>\n"
            + "\n".join(_li(label, href) for label, href in landmark_items)
            + "\n    </ol>\n  </nav>"
        )
    if pagelist_items:
        sections.append(
            "  <nav epub:type=\"page-list\" id=\"page-list\">\n"
            "    <ol>\n"
            + "\n".join(_li(label, href) for label, href in pagelist_items)
            + "\n    </ol>\n  </nav>"
        )
    body = "\n".join(sections)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>{title}</title></head>
<body>
{body}
</body>
</html>
""".encode()


def _encryption_xml(font_href: str) -> bytes:
    """Build a META-INF/encryption.xml that obfuscates only a font resource."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <EncryptedData xmlns="http://www.w3.org/2001/04/xmlenc#">
    <EncryptionMethod Algorithm="http://www.idpf.org/2008/embedding"/>
    <CipherData>
      <CipherReference URI="{font_href}"/>
    </CipherData>
  </EncryptedData>
</encryption>
""".encode()


def _write_epub(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # mimetype must be first and uncompressed for strict EPUB, but many
        # readers accept deflated; write uncompressed for correctness.
        if "mimetype" in files:
            zf.writestr("mimetype", files["mimetype"], compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            if name == "mimetype":
                continue
            zf.writestr(name, data)
    return path


def make_normal_chapters(out_dir: Path) -> Path:
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>The morning light spilled across the valley and warmed the stone walls.</p>"
        "<p>Birds called from the hedgerows while the travelers packed their bags for the road ahead.</p>",
        title="Chapter 1",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>By afternoon the road had turned to dust and the hills shimmered in the heat.</p>"
        "<p>They walked without speaking for a long while, each lost in private thought.</p>",
        title="Chapter 2",
    )
    ch3 = _xhtml(
        "<h1>Chapter 3</h1>"
        "<p>Night fell and the stars were sharp and cold above the silent encampment.</p>"
        "<p>Someone kept watch while the others slept beneath thin blankets.</p>",
        title="Chapter 3",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Normal Chapters",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
                ("c2", "chapter2.xhtml", "application/xhtml+xml", ""),
                ("c3", "chapter3.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2", "c3"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Normal Chapters",
            [
                ("Chapter 1", "chapter1.xhtml", 1),
                ("Chapter 2", "chapter2.xhtml", 2),
                ("Chapter 3", "chapter3.xhtml", 3),
            ],
        ),
        "OEBPS/chapter1.xhtml": ch1,
        "OEBPS/chapter2.xhtml": ch2,
        "OEBPS/chapter3.xhtml": ch3,
    }
    return _write_epub(out_dir / "normal_chapters.epub", files)


def make_missing_toc(out_dir: Path) -> Path:
    ch1 = _xhtml(
        "<h1>Chapter 1</h1><p>First chapter text without any navigation file.</p>",
        title="Chapter 1",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1><p>Second chapter continues the story.</p>",
        title="Chapter 2",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Missing TOC",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
                ("c2", "chapter2.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": ch1,
        "OEBPS/chapter2.xhtml": ch2,
    }
    return _write_epub(out_dir / "missing_toc.epub", files)


def make_chapter_split_files(out_dir: Path) -> Path:
    part_a = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>This chapter begins in the first file with enough prose for a real body.</p>"
        "<p>The sentence continues across the document boundary soon, carrying the plot forward.</p>",
        title="Chapter 1 part A",
    )
    part_b = _xhtml(
        "<p>And here is the continuation of Chapter 1 in a second file.</p>"
        "<p>Still the same chapter, no new heading.</p>",
        title="Chapter 1 part B",
    )
    part_c = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>A new chapter starts here with a full paragraph of narrative text to analyze.</p>",
        title="Chapter 2",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Split Chapter",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("p1", "ch1a.xhtml", "application/xhtml+xml", ""),
                ("p2", "ch1b.xhtml", "application/xhtml+xml", ""),
                ("p3", "ch2.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["p1", "p2", "p3"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Split Chapter",
            [
                ("Chapter 1", "ch1a.xhtml", 1),
                ("Chapter 2", "ch2.xhtml", 2),
            ],
        ),
        "OEBPS/ch1a.xhtml": part_a,
        "OEBPS/ch1b.xhtml": part_b,
        "OEBPS/ch2.xhtml": part_c,
    }
    return _write_epub(out_dir / "chapter_split_files.epub", files)


def make_multi_chapter_file(out_dir: Path) -> Path:
    # NCX points at #c1/#c2/#c3 — body must carry matching ids. Paragraphs are
    # long enough that sections are promoted to real chapters, not stubs.
    body = """
<div id="c1">
<h1>Chapter 1</h1>
<p>Alpha paragraph in the first chapter with enough narrative text to count as a real body.</p>
<p>Another paragraph still in chapter one describing the travelers and their long journey ahead.</p>
</div>
<div id="c2">
<h1>Chapter 2</h1>
<p>Beta paragraph begins chapter two with more than a short stub of continuous prose content.</p>
</div>
<div id="c3">
<h1>Chapter 3</h1>
<p>Gamma closes the multi-chapter file after a full paragraph of closing narrative detail.</p>
</div>
"""
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Multi Chapter File",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("all", "all.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["all"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Multi Chapter File",
            [
                ("Chapter 1", "all.xhtml#c1", 1),
                ("Chapter 2", "all.xhtml#c2", 2),
                ("Chapter 3", "all.xhtml#c3", 3),
            ],
        ),
        "OEBPS/all.xhtml": _xhtml(body, title="All Chapters"),
    }
    return _write_epub(out_dir / "multi_chapter_file.epub", files)


def make_dialogue(out_dir: Path) -> Path:
    body = """
<h1>Chapter 1</h1>
<p>“Where are we going?” she asked.</p>
<p>“North,” he said. “Before the weather turns.”</p>
<p>‘Are you certain?’</p>
<p>—I have never been more certain, he replied.</p>
<p>The wind answered for them both.</p>
"""
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Dialogue Sample",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": _xhtml(body, title="Dialogue"),
    }
    return _write_epub(out_dir / "dialogue.epub", files)


def make_poetry(out_dir: Path) -> Path:
    body = """
<h1>Chapter 1</h1>
<p>A short prose lead-in.</p>
<pre class="poem">The woods are lovely,
dark and deep,
But I have promises
to keep.</pre>
<div class="verse">
Line one of verse<br/>
Line two of verse<br/>
Line three of verse
</div>
"""
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Poetry Sample",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": _xhtml(body, title="Poetry"),
    }
    return _write_epub(out_dir / "poetry.epub", files)


def make_malformed_html(out_dir: Path) -> Path:
    # Intentionally broken: unclosed tags, mismatched nesting, stray junk.
    body = """
<h1>Chapter 1</h1>
<p>This paragraph has <em>unclosed emphasis and <b>bold
<p>Next paragraph should still be recoverable with spaces between <span>inline</span>tags fixed carefully.</p>
<div><p>Words must not merge across<em>removed</em>tags.</p>
"""
    raw = f"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Malformed</title>
<body>
{body}
""".encode()
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Malformed HTML",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": raw,
    }
    return _write_epub(out_dir / "malformed_html.epub", files)


def make_unicode_punctuation(out_dir: Path) -> Path:
    body = """
<h1>Chapter 1</h1>
<p>She said, “It’s a beautiful day—isn’t it?”</p>
<p>The café’s naïve façade belied the storm…</p>
<p>Numbers: 3–4 degrees; em-dash—here.</p>
<p>Soft\u00adhyphenated word and non\u00a0breaking space.</p>
"""
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Unicode Punctuation",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": _xhtml(body, title="Unicode"),
    }
    return _write_epub(out_dir / "unicode_punctuation.epub", files)


def make_empty_spine(out_dir: Path) -> Path:
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Empty Spine",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=[],  # empty spine
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": _xhtml("<p>Orphan content not in spine.</p>"),
    }
    return _write_epub(out_dir / "empty_spine.epub", files)


def make_no_chapters(out_dir: Path) -> Path:
    p1 = _xhtml(
        "<p>Continuous prose without any chapter headings at all.</p>"
        "<p>Another paragraph of the same unbroken narrative flow.</p>",
        title="Part A",
    )
    p2 = _xhtml(
        "<p>Still no chapters here, only neutral sections by spine order.</p>",
        title="Part B",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="No Chapters",
            creator="Fixture Author",
            manifest_items=[
                ("a", "a.xhtml", "application/xhtml+xml", ""),
                ("b", "b.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["a", "b"],
            ncx_id=None,
        ),
        "OEBPS/a.xhtml": p1,
        "OEBPS/b.xhtml": p2,
    }
    return _write_epub(out_dir / "no_chapters.epub", files)


def make_toc_stubs_and_boilerplate(out_dir: Path) -> Path:
    """TOC page with empty chapter stubs + real chapters + publisher ads.

    Mimics Animal Farm / Beloved: a Contents XHTML lists Chapter N as
    headings with no body, while real chapter files hold the prose.
    """
    toc = _xhtml(
        "<h1>Contents</h1>"
        "<h2>Chapter 1</h2>"
        "<h2>Chapter 2</h2>"
        "<h2>Chapter 3</h2>",
        title="Contents",
    )
    title_page = _xhtml(
        "<p>ISBN:titlepage_image,open_to_titlepage</p><p>title page</p>",
        title="Title Page",
    )
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>Mr Jones of the Manor Farm had locked the hen-houses for the night, "
        "but was too drunk to remember to shut the pop-holes.</p>"
        "<p>With the ring of light from his lantern dancing from side to side, "
        "he lurched across the yard.</p>",
        title="Chapter 1",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>Three nights later old Major died peacefully in his sleep. "
        "His body was buried at the foot of the orchard.</p>",
        title="Chapter 2",
    )
    ch3 = _xhtml(
        "<h1>Chapter 3</h1>"
        "<p>How they toiled and sweated to get the hay in! But their efforts "
        "were rewarded by a harvest that was larger than they had hoped.</p>",
        title="Chapter 3",
    )
    buy = _xhtml(
        "<h1>Buy the Book</h1>"
        "<p>Visit www.hmhco.com or your favorite retailer to purchase the book "
        "in its many formats.</p>",
        title="Buy the Book",
    )
    about = _xhtml(
        "<h1>About the Author</h1>"
        "<p>Eric Arthur Blair was born in 1903 in India and wrote under the "
        "name George Orwell.</p>",
        title="About the Author",
    )
    also = _xhtml(
        "<h1>Also by Toni Morrison</h1>"
        "<p>Song of Solomon</p><p>Jazz</p>",
        title="Also by Toni Morrison",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="TOC Stubs Boilerplate",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("tp", "titlepage.xhtml", "application/xhtml+xml", ""),
                ("toc", "contents.xhtml", "application/xhtml+xml", ""),
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
                ("c2", "chapter2.xhtml", "application/xhtml+xml", ""),
                ("c3", "chapter3.xhtml", "application/xhtml+xml", ""),
                ("buy", "buy.xhtml", "application/xhtml+xml", ""),
                ("about", "about.xhtml", "application/xhtml+xml", ""),
                ("also", "also.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["tp", "toc", "c1", "c2", "c3", "buy", "about", "also"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "TOC Stubs Boilerplate",
            [
                ("Title Page", "titlepage.xhtml", 1),
                ("Contents", "contents.xhtml", 2),
                ("Chapter 1", "chapter1.xhtml", 3),
                ("Chapter 2", "chapter2.xhtml", 4),
                ("Chapter 3", "chapter3.xhtml", 5),
                ("Buy the Book", "buy.xhtml", 6),
                ("About the Author", "about.xhtml", 7),
                ("Also by Toni Morrison", "also.xhtml", 8),
            ],
        ),
        "OEBPS/titlepage.xhtml": title_page,
        "OEBPS/contents.xhtml": toc,
        "OEBPS/chapter1.xhtml": ch1,
        "OEBPS/chapter2.xhtml": ch2,
        "OEBPS/chapter3.xhtml": ch3,
        "OEBPS/buy.xhtml": buy,
        "OEBPS/about.xhtml": about,
        "OEBPS/also.xhtml": also,
    }
    return _write_epub(out_dir / "toc_stubs_boilerplate.epub", files)


def make_nav_titled_chapters(out_dir: Path) -> Path:
    """Chapters identified via NCX titles without internal Chapter headings.

    Mimics Catch-22 / Sula: substantial body text with nav labels like
    ``1 THE TEXAN`` or ``Chapter 1919``, but no in-body heading split.
    """
    c1 = _xhtml(
        (
            "<p>The Texan turned out to be good-natured, generous and likeable. "
            "In three days no one could stand him. </p>"
        )
        * 12,
        title="c1",
    )
    c2 = _xhtml(
        (
            "<p>Clevinger was a troublemaker and a wise guy. "
            "He knew everything about literature except how to enjoy it. </p>"
        )
        * 12,
        title="c2",
    )
    c3 = _xhtml(
        (
            "<p>Chapter nineteen nineteen opened with a funeral that nobody "
            "wanted to attend in the Bottom. </p>"
        )
        * 12,
        title="c3",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Nav Titled Chapters",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "c1.xhtml", "application/xhtml+xml", ""),
                ("c2", "c2.xhtml", "application/xhtml+xml", ""),
                ("c3", "c3.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2", "c3"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Nav Titled Chapters",
            [
                ("1 THE TEXAN", "c1.xhtml", 1),
                ("2 CLEVINGER", "c2.xhtml", 2),
                ("Chapter 1919", "c3.xhtml", 3),
            ],
        ),
        "OEBPS/c1.xhtml": c1,
        "OEBPS/c2.xhtml": c2,
        "OEBPS/c3.xhtml": c3,
    }
    return _write_epub(out_dir / "nav_titled_chapters.epub", files)


def make_epub3_nav(out_dir: Path) -> Path:
    """EPUB 3.0 package using a nav document (properties="nav") instead of NCX.

    Includes a landmarks nav and a page-list nav alongside the toc nav; the
    page-list must never be treated as chapter table-of-contents evidence.
    """
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>The engine hummed as the shuttle broke atmosphere for the first time in years.</p>"
        "<p>Nobody on the bridge spoke until the stars steadied into their long familiar pattern.</p>",
        title="Chapter 1",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>Static crackled through the comms as the crew waited for a reply that never came.</p>"
        "<p>Somewhere beyond the hull the silence stretched on, patient and entirely indifferent.</p>",
        title="Chapter 2",
    )
    ch3 = _xhtml(
        "<h1>Chapter 3</h1>"
        "<p>Landfall brought silence, and silence brought its own kind of quiet dread.</p>"
        "<p>They stepped onto the new ground together, unsure of what the quiet truly meant.</p>",
        title="Chapter 3",
    )
    nav = _nav_xhtml(
        toc_items=[
            ("Chapter 1", "chapter1.xhtml"),
            ("Chapter 2", "chapter2.xhtml"),
            ("Chapter 3", "chapter3.xhtml"),
        ],
        landmark_items=[
            ("Cover", "chapter1.xhtml"),
            ("Start of Content", "chapter1.xhtml"),
        ],
        pagelist_items=[
            ("1", "chapter1.xhtml#page1"),
            ("2", "chapter2.xhtml#page2"),
            ("3", "chapter3.xhtml#page3"),
        ],
        title="Contents",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="EPUB3 Nav",
            creator="Fixture Author",
            manifest_items=[
                ("nav", "nav.xhtml", "application/xhtml+xml", "nav"),
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
                ("c2", "chapter2.xhtml", "application/xhtml+xml", ""),
                ("c3", "chapter3.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2", "c3"],
            ncx_id=None,
            version="3.0",
        ),
        "OEBPS/nav.xhtml": nav,
        "OEBPS/chapter1.xhtml": ch1,
        "OEBPS/chapter2.xhtml": ch2,
        "OEBPS/chapter3.xhtml": ch3,
    }
    return _write_epub(out_dir / "epub3_nav.epub", files)


def make_nested_directories(out_dir: Path) -> Path:
    """Non-flat layout with duplicate basenames in different directories.

    OPF lives at ``OPS/package.opf``; both chapters are named ``ch01.xhtml``
    but live under ``Text/part1/`` and ``Text/part2/`` respectively. Wrong-file
    lookups would surface as swapped/duplicated chapter text.
    """
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>In the first wing of the manuscript, the story of Part One unfolds slowly beneath dusty rafters.</p>"
        "<p>Every page here smells faintly of the cedar chest where it was kept for so many decades.</p>",
        title="Part One Chapter",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>Across the courtyard in Part Two, an entirely different tale begins under a brighter sky.</p>"
        "<p>The handwriting changes here, looser and faster, as if the second author were in a hurry.</p>",
        title="Part Two Chapter",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml("OPS/package.opf"),
        "OPS/package.opf": _opf(
            title="Nested Directories",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "Text/part1/ch01.xhtml", "application/xhtml+xml", ""),
                ("c2", "Text/part2/ch01.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2"],
        ),
        "OPS/toc.ncx": _ncx(
            "Nested Directories",
            [
                ("Chapter 1", "Text/part1/ch01.xhtml", 1),
                ("Chapter 2", "Text/part2/ch01.xhtml", 2),
            ],
        ),
        "OPS/Text/part1/ch01.xhtml": ch1,
        "OPS/Text/part2/ch01.xhtml": ch2,
    }
    return _write_epub(out_dir / "nested_directories.epub", files)


def make_percent_encoded_hrefs(out_dir: Path) -> Path:
    """Manifest/NCX hrefs use ``%20`` while ZIP entries have literal spaces."""
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>The letter arrived by courier, its wax seal still warm from the journey through town.</p>"
        "<p>She turned it over twice before setting it down, unwilling to break the seal just yet.</p>",
        title="Chapter One",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>By the time she opened it, the whole household already suspected the news it carried.</p>"
        "<p>Even the youngest of them had noticed how quiet the kitchen had grown that morning.</p>",
        title="Chapter Two",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Percent Encoded Hrefs",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "Chapter%20One.xhtml", "application/xhtml+xml", ""),
                ("c2", "Chapter%20Two.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Percent Encoded Hrefs",
            [
                ("Chapter 1", "Chapter%20One.xhtml", 1),
                ("Chapter 2", "Chapter%20Two.xhtml", 2),
            ],
        ),
        "OEBPS/Chapter One.xhtml": ch1,
        "OEBPS/Chapter Two.xhtml": ch2,
    }
    return _write_epub(out_dir / "percent_encoded_hrefs.epub", files)


def make_latin1_encoding(out_dir: Path) -> Path:
    """XHTML declared and encoded as ISO-8859-1 (real Latin-1 bytes, e.g. 0xE9)."""
    raw_text = (
        "<h1>Chapter 1</h1>"
        "<p>The caf\u00e9 on the corner served a na\u00efve blend of coffee and something stronger.</p>"
        "<p>R\u00e9sum\u00e9s were exchanged over cr\u00e8me br\u00fbl\u00e9e and quiet conversation.</p>"
    )
    xhtml = f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Chapter 1</title></head>
<body>
{raw_text}
</body>
</html>
""".encode(
        "iso-8859-1"
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Latin1 Encoding",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": xhtml,
    }
    return _write_epub(out_dir / "latin1_encoding.epub", files)


def make_nonlinear_spine(out_dir: Path) -> Path:
    """Spine with a ``linear="no"`` footnote/popup itemref between two chapters."""
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>The train pulled away from the platform just as snow began to fall over the tracks.</p>"
        "<p>Passengers pressed against the cold glass, watching the city fade into a pale grey blur.</p>",
        title="Chapter 1",
    )
    footnote = _xhtml(
        "<p>Footnote: the historical record of this rail line is disputed among local archivists.</p>",
        title="Footnote",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>Miles later the conductor announced a delay that nobody on board seemed to mind.</p>"
        "<p>The snow had thickened into a proper storm, and no one was in any hurry to arrive.</p>",
        title="Chapter 2",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Nonlinear Spine",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
                ("fn", "footnote.xhtml", "application/xhtml+xml", ""),
                ("c2", "chapter2.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "fn", "c2"],
            nonlinear_idrefs=["fn"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Nonlinear Spine",
            [
                ("Chapter 1", "chapter1.xhtml", 1),
                ("Chapter 2", "chapter2.xhtml", 2),
            ],
        ),
        "OEBPS/chapter1.xhtml": ch1,
        "OEBPS/footnote.xhtml": footnote,
        "OEBPS/chapter2.xhtml": ch2,
    }
    return _write_epub(out_dir / "nonlinear_spine.epub", files)


def make_font_obfuscation_only(out_dir: Path) -> Path:
    """encryption.xml that only obfuscates an embedded font (IDPF algorithm).

    Real chapter text is untouched; this must validate OK (warning at most),
    not be flagged as content DRM.
    """
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>The typeface on the title page had been embedded and obfuscated per the publisher's font license.</p>"
        "<p>None of the story text itself was encrypted, only the decorative display font used for headings.</p>",
        title="Chapter 1",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "META-INF/encryption.xml": _encryption_xml("OEBPS/Fonts/display.otf"),
        "OEBPS/content.opf": _opf(
            title="Font Obfuscation Only",
            creator="Fixture Author",
            manifest_items=[
                ("c1", "chapter1.xhtml", "application/xhtml+xml", ""),
                ("font1", "Fonts/display.otf", "application/vnd.ms-opentype", ""),
            ],
            spine_idrefs=["c1"],
            ncx_id=None,
        ),
        "OEBPS/chapter1.xhtml": ch1,
        "OEBPS/Fonts/display.otf": b"FAKEFONTDATA-OBFUSCATED-BYTES",
    }
    return _write_epub(out_dir / "font_obfuscation_only.epub", files)


def make_anchor_chapters(out_dir: Path) -> Path:
    """Single XHTML file with two ``<div id="...">`` sections and NCX anchors.

    Each section also carries an ``<h1>`` heading so normal heading-based
    splitting works even before/without anchor-based splitting support.
    """
    body = """
<div id="c1">
<h1>Chapter 1</h1>
<p>The lighthouse keeper trimmed the wick and watched the fog roll in across the point.</p>
<p>He had kept this watch for eleven years without missing a single stormy night.</p>
</div>
<div id="c2">
<h1>Chapter 2</h1>
<p>Down in the village the shopkeepers argued about whether the ferry would run at all today.</p>
<p>Nobody had heard from the mainland in over a week and the silence unsettled them.</p>
</div>
"""
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Anchor Chapters",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("content", "content.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["content"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Anchor Chapters",
            [
                ("Chapter 1", "content.xhtml#c1", 1),
                ("Chapter 2", "content.xhtml#c2", 2),
            ],
        ),
        "OEBPS/content.xhtml": _xhtml(body, title="Anchor Chapters"),
    }
    return _write_epub(out_dir / "anchor_chapters.epub", files)


def make_anchor_only(out_dir: Path) -> Path:
    """Single XHTML file split only via NCX anchors — no in-body headings."""
    body = (
        '<div id="s1"><p>The first untitled section runs long enough to '
        "read as real narrative prose rather than a stub.</p></div>"
        '<div id="s2"><p>The second untitled section is equally long and '
        "completely unrelated to the first one in subject matter.</p></div>"
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Anchor Only",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("content", "content.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["content"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Anchor Only",
            [
                ("Section One", "content.xhtml#s1", 1),
                ("Section Two", "content.xhtml#s2", 2),
            ],
        ),
        "OEBPS/content.xhtml": _xhtml(body, title="Anchor Only"),
    }
    return _write_epub(out_dir / "anchor_only.epub", files)


def make_opf_at_root(out_dir: Path) -> Path:
    """Package document sits at the ZIP root with no OEBPS-style wrapper."""
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>Every file in this archive lives beside the package document at the top of the zip.</p>"
        "<p>No nested folder hides the chapters away from a reader that expects a flat layout.</p>",
        title="Chapter 1",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>No OEBPS folder wraps the content, which some minimal readers still produce today.</p>"
        "<p>Older or hand-rolled tools sometimes skip that convention entirely without warning.</p>",
        title="Chapter 2",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml("content.opf"),
        "content.opf": _opf(
            title="OPF At Root",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "ch1.xhtml", "application/xhtml+xml", ""),
                ("c2", "ch2.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2"],
        ),
        "toc.ncx": _ncx(
            "OPF At Root",
            [
                ("Chapter 1", "ch1.xhtml", 1),
                ("Chapter 2", "ch2.xhtml", 2),
            ],
        ),
        "ch1.xhtml": ch1,
        "ch2.xhtml": ch2,
    }
    return _write_epub(out_dir / "opf_at_root.epub", files)


def make_chapter_with_gutenberg_license(out_dir: Path) -> Path:
    """Last chapter file also contains the Project Gutenberg license.

    Nav lists both the chapter title and the license against the same href —
    the literary body must remain a chapter; only the license is back matter.
    """
    ch1 = _xhtml(
        "<h1>Chapter 1</h1>"
        "<p>The morning light spilled across the valley and warmed the stone walls.</p>"
        "<p>Birds called from the hedgerows while the travelers packed their bags.</p>",
        title="Chapter 1",
    )
    ch2 = _xhtml(
        "<h1>Chapter 2</h1>"
        "<p>By afternoon the road had turned to dust and the hills shimmered in the heat.</p>"
        "<p>They reached the river crossing before dusk and made camp beneath the oaks.</p>"
        "<p>*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***</p>"
        "<p>START: FULL LICENSE</p>"
        "<h2>THE FULL PROJECT GUTENBERG LICENSE</h2>"
        "<p>1.A. By reading or using any part of this Project Gutenberg electronic work, "
        "you indicate that you agree to comply with the full license.</p>"
        "<p>1.B. Project Gutenberg is a registered trademark of the literary archive.</p>",
        title="Chapter 2",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Chapter With Gutenberg License",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "ch1.xhtml", "application/xhtml+xml", ""),
                ("c2", "ch2.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Chapter With Gutenberg License",
            [
                ("Chapter 1", "ch1.xhtml", 1),
                ("Chapter 2", "ch2.xhtml", 2),
                ("THE FULL PROJECT GUTENBERG LICENSE", "ch2.xhtml", 3),
            ],
        ),
        "OEBPS/ch1.xhtml": ch1,
        "OEBPS/ch2.xhtml": ch2,
    }
    return _write_epub(out_dir / "chapter_with_gutenberg_license.epub", files)


def make_contents_nav_on_body(out_dir: Path) -> Path:
    """Body-rich first file also has a Contents nav label (PG-style).

    Must not be swallowed as front-matter TOC; Stave/Chapter body stays analyzable.
    """
    body = _xhtml(
        "<h1>CONTENTS</h1>"
        "<p>STAVE I. MARLEY'S GHOST</p>"
        "<p>STAVE II. THE FIRST OF THE THREE SPIRITS</p>"
        "<h1>STAVE ONE.</h1>"
        "<h2>MARLEY'S GHOST.</h2>"
        "<p>Marley was dead, to begin with. There is no doubt whatever about that.</p>"
        "<p>The register of his burial was signed by the clergyman, the clerk, "
        "the undertaker, and the chief mourner.</p>"
        "<p>Scrooge knew he was dead? Of course he did. How could it be otherwise?</p>",
        title="Stave One",
    )
    ch2 = _xhtml(
        "<h1>STAVE TWO.</h1>"
        "<p>When Scrooge awoke it was so dark that looking out of bed he could scarcely "
        "distinguish the transparent window from the opaque walls of his chamber.</p>"
        "<p>He was endeavouring to pierce the darkness with his ferret eyes when the chimes "
        "of a neighbouring church struck the four quarters.</p>",
        title="Stave Two",
    )
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": _container_xml(),
        "OEBPS/content.opf": _opf(
            title="Contents Nav On Body",
            creator="Fixture Author",
            manifest_items=[
                ("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("c1", "ch1.xhtml", "application/xhtml+xml", ""),
                ("c2", "ch2.xhtml", "application/xhtml+xml", ""),
            ],
            spine_idrefs=["c1", "c2"],
        ),
        "OEBPS/toc.ncx": _ncx(
            "Contents Nav On Body",
            [
                ("CONTENTS", "ch1.xhtml", 1),
                ("STAVE ONE.", "ch1.xhtml", 2),
                ("MARLEY'S GHOST.", "ch1.xhtml", 3),
                ("STAVE TWO.", "ch2.xhtml", 4),
            ],
        ),
        "OEBPS/ch1.xhtml": body,
        "OEBPS/ch2.xhtml": ch2,
    }
    return _write_epub(out_dir / "contents_nav_on_body.epub", files)


BUILDERS = {
    "normal_chapters": make_normal_chapters,
    "missing_toc": make_missing_toc,
    "chapter_split_files": make_chapter_split_files,
    "multi_chapter_file": make_multi_chapter_file,
    "dialogue": make_dialogue,
    "poetry": make_poetry,
    "malformed_html": make_malformed_html,
    "unicode_punctuation": make_unicode_punctuation,
    "empty_spine": make_empty_spine,
    "no_chapters": make_no_chapters,
    "toc_stubs_boilerplate": make_toc_stubs_and_boilerplate,
    "nav_titled_chapters": make_nav_titled_chapters,
    "epub3_nav": make_epub3_nav,
    "nested_directories": make_nested_directories,
    "percent_encoded_hrefs": make_percent_encoded_hrefs,
    "latin1_encoding": make_latin1_encoding,
    "nonlinear_spine": make_nonlinear_spine,
    "font_obfuscation_only": make_font_obfuscation_only,
    "anchor_chapters": make_anchor_chapters,
    "anchor_only": make_anchor_only,
    "opf_at_root": make_opf_at_root,
    "chapter_with_gutenberg_license": make_chapter_with_gutenberg_license,
    "contents_nav_on_body": make_contents_nav_on_body,
}


def build_all_fixtures(out_dir: Path | str | None = None) -> dict[str, Path]:
    """Generate all synthetic EPUB fixtures and return a name→path map."""
    target = Path(out_dir) if out_dir else Path(__file__).resolve().parent / "epubs"
    target.mkdir(parents=True, exist_ok=True)
    results: dict[str, Path] = {}
    for name, builder in BUILDERS.items():
        path = builder(target)
        results[name] = path
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic EPUB test fixtures.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: tests/fixtures/epubs).",
    )
    args = parser.parse_args(argv)
    built = build_all_fixtures(args.out)
    for name, path in built.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
