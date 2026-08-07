"""EPUB package parsing: OPF manifest/spine, NCX, and EPUB 3 navigation.

Reading order is taken primarily from the OPF spine. Navigation documents
and NCX provide supporting evidence for titles and boundaries but are never
treated as universally reliable.
"""

from __future__ import annotations

import logging
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from ebooklib import epub

logger = logging.getLogger(__name__)

OPF_NS = {
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
}


@dataclass
class ManifestItem:
    """One item from the OPF manifest."""

    id: str
    href: str
    media_type: str
    properties: list[str] = field(default_factory=list)


@dataclass
class SpineItem:
    """One itemref from the OPF spine in reading order."""

    index: int
    idref: str
    href: str
    media_type: str
    linear: bool = True
    properties: list[str] = field(default_factory=list)


@dataclass
class NavPoint:
    """A navigation point from NCX or the EPUB 3 nav document."""

    label: str
    href: str
    anchor: str | None = None
    play_order: int | None = None
    level: int = 0
    source: str = "unknown"  # ncx | nav | landmarks


@dataclass
class ParsedEpub:
    """Structured view of an EPUB package and navigation."""

    path: Path
    epub_version: str | None = None
    package_path: str | None = None
    manifest: dict[str, ManifestItem] = field(default_factory=dict)
    spine: list[SpineItem] = field(default_factory=list)
    ncx_points: list[NavPoint] = field(default_factory=list)
    nav_points: list[NavPoint] = field(default_factory=list)
    landmarks: list[NavPoint] = field(default_factory=list)
    metadata_raw: dict[str, Any] = field(default_factory=dict)
    book: epub.EpubBook | None = None
    warnings: list[str] = field(default_factory=list)
    # Lazily filled: normalized ZIP entry name -> actual archive member name.
    # Avoids rebuilding the namelist map on every spine-item content read.
    _zip_name_index: dict[str, str] | None = field(default=None, repr=False, compare=False)

    @property
    def reading_order_hrefs(self) -> list[str]:
        """Linear spine hrefs in reading order."""
        return [item.href for item in self.spine if item.linear]

    def get_item_content(self, href: str) -> bytes | None:
        """Return raw bytes for a manifest href, or None if missing.

        Two sources are considered:

        * a direct ZIP read of the raw bytes, and
        * ebooklib's parsed ``EpubHtml`` item, which repairs common markup
          errors (unclosed/misnested tags) via an internal lxml pass but
          always re-serializes as UTF-8 — silently corrupting documents
          declared in another encoding (e.g. ISO-8859-1) in the process.

        Ebooklib's repaired content is preferred when the raw bytes declare
        UTF-8 (or no encoding at all, the common case) since its markup
        recovery is valuable. Raw ZIP bytes are used whenever a non-UTF-8
        encoding is declared, so our own encoding-aware decoder in
        ``html_extract`` gets an unmangled chance at it, and as the fallback
        whenever ebooklib has no matching item.

        Hrefs are URL-decoded and normalized before comparison so that
        percent-encoded paths and ``./`` / ``../`` segments still resolve.
        Exact path matches are always preferred; basename-only matches are
        only used when unambiguous, to avoid silently returning content
        from the wrong directory.
        """
        raw_bytes: bytes | None = None
        try:
            with zipfile.ZipFile(self.path, "r") as zf:
                if self._zip_name_index is None:
                    index: dict[str, str] = {}
                    for n in zf.namelist():
                        index.setdefault(_normalize_href(n), n)
                    self._zip_name_index = index
                raw_bytes = zf.read(_zip_name(zf, href, name_index=self._zip_name_index))
        except (KeyError, OSError, zipfile.BadZipFile):
            raw_bytes = None

        if raw_bytes is not None and not _is_utf8_or_unspecified(raw_bytes):
            return raw_bytes

        ebooklib_bytes = self._ebooklib_item_content(href)
        if ebooklib_bytes is not None:
            return ebooklib_bytes
        return raw_bytes

    def _ebooklib_item_content(self, href: str) -> bytes | None:
        """Best-effort lookup of *href* among ebooklib's parsed items."""
        if self.book is None:
            return None
        target = _normalize_href(href)
        if not target or target == ".":
            return None
        target_cf = target.casefold()
        target_basename_cf = posixpath.basename(target).casefold()
        target_dir = posixpath.dirname(target)

        scored: list[tuple[int, Any]] = []
        for item in self.book.get_items():
            name = _normalize_href(item.get_name())
            if not name:
                continue
            if name == target:
                return item.get_content()
            if name.casefold() == target_cf:
                scored.append((90, item))
            elif name.endswith("/" + target) or target.endswith("/" + name):
                scored.append((70, item))
            elif posixpath.basename(name).casefold() == target_basename_cf:
                same_dir = posixpath.dirname(name) == target_dir
                scored.append((50 if same_dir else 10, item))

        if not scored:
            return None

        best_score = max(score for score, _ in scored)
        best_items = [item for score, item in scored if score == best_score]
        if best_score >= 50 or len(best_items) == 1:
            return best_items[0].get_content()

        # Multiple items share only a bare basename — refuse to guess wrong.
        self.warnings.append(
            f"Ambiguous content lookup for href {href!r}: "
            f"{len(best_items)} candidates share a basename with no clear match."
        )
        return None


def parse_epub(path: Path | str) -> ParsedEpub:
    """Parse package document, spine, manifest, NCX, and nav document.

    Uses ebooklib for item access and direct ZIP/XML parsing for reliable
    spine order and navigation extraction.
    """
    epub_path = Path(path).resolve()
    result = ParsedEpub(path=epub_path)

    try:
        book = epub.read_epub(str(epub_path), options={"ignore_ncx": False})
        result.book = book
    except Exception as exc:  # noqa: BLE001
        logger.exception("ebooklib failed to read %s", epub_path)
        result.warnings.append(f"ebooklib read failed: {exc}")
        # Continue with ZIP-level parsing where possible.

    with zipfile.ZipFile(epub_path, "r") as zf:
        package_path = _locate_package(zf)
        result.package_path = package_path
        if not package_path:
            result.warnings.append("No package document found.")
            return result

        try:
            opf_data = zf.read(package_path)
            opf_root = ET.fromstring(opf_data)
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(f"Failed to parse OPF: {exc}")
            return result

        result.epub_version = opf_root.attrib.get("version")
        package_dir = posixpath.dirname(package_path)

        result.manifest = _parse_manifest(opf_root, package_dir)
        result.spine = _parse_spine(opf_root, result.manifest)
        result.metadata_raw = _parse_metadata(opf_root)

        # NCX
        ncx_item = _find_manifest_by_type(result.manifest, "application/x-dtbncx+xml")
        if ncx_item:
            try:
                ncx_bytes = zf.read(_zip_name(zf, ncx_item.href))
                result.ncx_points = _parse_ncx(ncx_bytes, posixpath.dirname(ncx_item.href))
            except Exception as exc:  # noqa: BLE001
                result.warnings.append(f"NCX parse failed: {exc}")

        # EPUB 3 nav document
        nav_item = _find_nav_document(result.manifest)
        if nav_item:
            try:
                nav_bytes = zf.read(_zip_name(zf, nav_item.href))
                nav_pts, landmarks = _parse_nav_document(
                    nav_bytes, posixpath.dirname(nav_item.href)
                )
                result.nav_points = nav_pts
                result.landmarks = landmarks
            except Exception as exc:  # noqa: BLE001
                result.warnings.append(f"Nav document parse failed: {exc}")

    if not result.spine:
        result.warnings.append("Spine is empty or could not be resolved.")

    logger.info(
        "Parsed EPUB %s: version=%s spine=%d manifest=%d ncx=%d nav=%d",
        epub_path.name,
        result.epub_version,
        len(result.spine),
        len(result.manifest),
        len(result.ncx_points),
        len(result.nav_points),
    )
    return result


_XML_ENCODING_DECL_RE = re.compile(
    rb"<\?xml[^>]*\bencoding=[\"']([^\"']+)[\"']", re.IGNORECASE
)
_META_CHARSET_RE = re.compile(
    rb"<meta[^>]+charset\s*=\s*[\"']?\s*([a-zA-Z0-9_\-]+)", re.IGNORECASE
)
_UTF8_ALIASES = frozenset({"utf-8", "utf8", "us-ascii", "ascii"})


def _is_utf8_or_unspecified(data: bytes) -> bool:
    """True unless the document declares a non-UTF-8 encoding.

    Checks the XML prolog first, then an HTML ``meta charset`` declaration,
    so Latin-1 (etc.) content documents without an XML decl are not handed to
    ebooklib's UTF-8 re-serializer.
    """
    head = data[:4096]
    match = _XML_ENCODING_DECL_RE.search(head) or _META_CHARSET_RE.search(head)
    if not match:
        return True
    encoding = match.group(1).decode("ascii", errors="ignore").strip().lower()
    return not encoding or encoding in _UTF8_ALIASES


def _local_name(tag: str) -> str:
    """Return the local (namespace-stripped) part of an ElementTree tag name."""
    if not tag:
        return tag
    idx = tag.rfind("}")
    return tag[idx + 1 :] if idx != -1 else tag


def _normalize_href(href: str) -> str:
    """URL-decode, strip fragments/``./`` prefixes, and normalize a href."""
    h = unquote(href or "").replace("\\", "/")
    h = h.split("#", 1)[0]
    while h.startswith("./"):
        h = h[2:]
    if not h:
        return h
    return posixpath.normpath(h)


def _locate_package(zf: zipfile.ZipFile) -> str | None:
    container_name = None
    names = zf.namelist()
    lower_map = {n.lower(): n for n in names}
    for candidate in ("META-INF/container.xml", "meta-inf/container.xml"):
        if candidate in names:
            container_name = candidate
            break
        hit = lower_map.get(candidate.lower())
        if hit is not None:
            container_name = hit
            break
    if container_name is None:
        return None
    try:
        data = zf.read(container_name)
        root = ET.fromstring(data)
    except Exception:  # noqa: BLE001
        return None
    for el in root.iter():
        if _local_name(el.tag) == "rootfile":
            full_path = el.attrib.get("full-path")
            if not full_path:
                return None
            decoded = unquote(full_path)
            while decoded.startswith("./"):
                decoded = decoded[2:]
            return decoded or unquote(full_path)
    return None


def _resolve_href(package_dir: str, href: str) -> str:
    decoded = unquote(href or "")
    if not decoded:
        return decoded
    # Drop leading ./ before joining so package_dir + ./ch.xhtml doesn't
    # produce a doubled relative form that fails ZIP lookups.
    while decoded.startswith("./"):
        decoded = decoded[2:]
    if not decoded:
        return decoded
    if package_dir:
        decoded = posixpath.join(package_dir, decoded)
    return posixpath.normpath(decoded)


def _parse_manifest(opf_root: ET.Element, package_dir: str) -> dict[str, ManifestItem]:
    manifest: dict[str, ManifestItem] = {}
    for item in opf_root.iter():
        if _local_name(item.tag) != "item":
            continue
        item_id = item.attrib.get("id")
        href = item.attrib.get("href")
        if not item_id or not href:
            continue
        props = item.attrib.get("properties", "").split()
        manifest[item_id] = ManifestItem(
            id=item_id,
            href=_resolve_href(package_dir, href),
            media_type=item.attrib.get("media-type", ""),
            properties=props,
        )
    return manifest


def _parse_spine(opf_root: ET.Element, manifest: dict[str, ManifestItem]) -> list[SpineItem]:
    spine_el = None
    for el in opf_root.iter():
        if _local_name(el.tag) == "spine":
            # Prefer the package spine element (direct child of package).
            spine_el = el
            # Don't break — last matching package-level spine wins typically
            # but first is fine; keep first.
            break
    if spine_el is None:
        return []

    items: list[SpineItem] = []
    index = 0
    for el in spine_el:
        if _local_name(el.tag) != "itemref":
            continue
        idref = el.attrib.get("idref")
        if not idref:
            continue
        manifest_item = manifest.get(idref)
        href = manifest_item.href if manifest_item else ""
        media_type = manifest_item.media_type if manifest_item else ""
        linear = el.attrib.get("linear", "yes").lower() != "no"
        props = el.attrib.get("properties", "").split()
        items.append(
            SpineItem(
                index=index,
                idref=idref,
                href=href,
                media_type=media_type,
                linear=linear,
                properties=props,
            )
        )
        index += 1
    return items


def _find_metadata_element(opf_root: ET.Element) -> ET.Element | None:
    for el in opf_root.iter():
        if _local_name(el.tag) == "metadata":
            return el
    return None


def _is_dc_field(tag: str, expected_local: str) -> bool:
    """True when *tag* is a Dublin Core ``<expected_local>`` metadata field.

    Accepts:

    * properly namespaced ``dc:*`` elements
    * bare (unnamespaced) elements of the right local name under ``<metadata>``
    * OPF-default-namespace elements of the same local name (some producers
      put ``<title>`` etc. under the package xmlns instead of ``dc``)

    Local-name equality alone is used elsewhere in the parser; restricting
    collection to the metadata element's children keeps unrelated same-named
    tags from leaking in.
    """
    if _local_name(tag) != expected_local:
        return False
    if not tag.startswith("{"):
        return True
    ns = tag[1 : tag.index("}")]
    return ns in {OPF_NS["dc"], OPF_NS["opf"], ""}


def _append_dc_text(meta: dict[str, Any], key: str, text: str | None) -> None:
    value = (text or "").strip()
    if not value:
        return
    meta["dc"].setdefault(key, [])
    bucket = meta["dc"][key]
    if isinstance(bucket, list) and value not in bucket:
        bucket.append(value)


def _parse_metadata(opf_root: ET.Element) -> dict[str, Any]:
    meta: dict[str, Any] = {"dc": {}, "meta": []}
    metadata_el = _find_metadata_element(opf_root)
    if metadata_el is None:
        return meta
    for el in metadata_el:
        tag = el.tag
        if _is_dc_field(tag, "title"):
            _append_dc_text(meta, "title", el.text)
        elif _is_dc_field(tag, "creator"):
            _append_dc_text(meta, "creator", el.text)
        elif _is_dc_field(tag, "language"):
            _append_dc_text(meta, "language", el.text)
        elif _is_dc_field(tag, "publisher"):
            _append_dc_text(meta, "publisher", el.text)
        elif _is_dc_field(tag, "date"):
            _append_dc_text(meta, "date", el.text)
        elif _is_dc_field(tag, "identifier"):
            value = (el.text or "").strip()
            if not value:
                continue
            meta["dc"].setdefault("identifier", [])
            if isinstance(meta["dc"]["identifier"], list):
                meta["dc"]["identifier"].append(
                    {
                        "value": value,
                        "id": el.attrib.get("id", ""),
                        "scheme": el.attrib.get(
                            "{http://www.idpf.org/2007/opf}scheme",
                            el.attrib.get("scheme", ""),
                        ),
                    }
                )
        elif _is_dc_field(tag, "description"):
            _append_dc_text(meta, "description", el.text)
        elif _is_dc_field(tag, "subject"):
            _append_dc_text(meta, "subject", el.text)
        elif _is_dc_field(tag, "rights"):
            _append_dc_text(meta, "rights", el.text)
        elif _local_name(tag) == "meta":
            entry = dict(el.attrib) | {"text": (el.text or "").strip()}
            meta["meta"].append(entry)
            # EPUB3 primary expression: <meta property="dc:title">...</meta>
            prop = (el.attrib.get("property") or "").strip().lower()
            text = (el.text or "").strip()
            if text and prop.startswith("dc:"):
                dc_key = prop.split(":", 1)[1]
                if dc_key in {
                    "title",
                    "creator",
                    "language",
                    "publisher",
                    "date",
                    "description",
                    "subject",
                    "rights",
                }:
                    _append_dc_text(meta, dc_key, text)

    # Prefer the first non-empty title as primary while still retaining all
    # collected titles (e.g. subtitle/alternate-script dc:title entries).
    titles = meta["dc"].get("title")
    if isinstance(titles, list) and titles and not titles[0]:
        first_non_empty = next((t for t in titles if t), None)
        if first_non_empty is not None:
            titles.remove(first_non_empty)
            titles.insert(0, first_non_empty)
    return meta


def _find_manifest_by_type(
    manifest: dict[str, ManifestItem], media_type: str
) -> ManifestItem | None:
    for item in manifest.values():
        if item.media_type == media_type:
            return item
    return None


def _find_nav_document(manifest: dict[str, ManifestItem]) -> ManifestItem | None:
    for item in manifest.values():
        if "nav" in item.properties:
            return item
    return None


def _zip_name(
    zf: zipfile.ZipFile,
    href: str,
    *,
    name_index: dict[str, str] | None = None,
) -> str:
    """Resolve *href* to the actual ZIP entry name, tolerating real-world quirks.

    Handles percent-encoding, case differences, and ``./``-prefixed paths.
    Full-path matches are always preferred over bare basename matches so a
    same-named file in a different directory is never returned by mistake.
    Ambiguous basename-only matches raise ``KeyError`` rather than guessing.
    """
    names = zf.namelist()
    if href in names:
        return href

    target = _normalize_href(href)
    if not target or target == ".":
        raise KeyError(href)

    if name_index is not None:
        hit = name_index.get(target)
        if hit is not None:
            return hit
        # Case-insensitive exact path via the cached index.
        target_cf = target.casefold()
        ci_hits = [n for norm, n in name_index.items() if norm.casefold() == target_cf]
        if len(ci_hits) == 1:
            return ci_hits[0]
        if len(ci_hits) > 1:
            raise KeyError(href)
    else:
        normalized = {n: _normalize_href(n) for n in names}
        for n, norm in normalized.items():
            if norm == target:
                return n

        target_cf = target.casefold()
        ci_hits = [n for n, norm in normalized.items() if norm.casefold() == target_cf]
        if len(ci_hits) == 1:
            return ci_hits[0]
        if len(ci_hits) > 1:
            raise KeyError(href)
        name_index = {norm: n for n, norm in normalized.items()}

    # Suffix / basename fallbacks — only when unambiguous.
    target_basename_cf = posixpath.basename(target).casefold()
    target_dir = posixpath.dirname(target)
    scored: list[tuple[int, str]] = []
    for norm, n in name_index.items():
        if not norm or norm == ".":
            continue
        if norm.endswith("/" + target) or target.endswith("/" + norm):
            scored.append((70, n))
        elif posixpath.basename(norm).casefold() == target_basename_cf:
            same_dir = posixpath.dirname(norm) == target_dir
            scored.append((50 if same_dir else 10, n))

    if scored:
        best_score = max(score for score, _ in scored)
        best_names = [n for score, n in scored if score == best_score]
        # Require a same-directory basename match, or a unique candidate.
        # Never pick arbitrarily among same-basename files in different dirs.
        if best_score >= 50 or len(best_names) == 1:
            return best_names[0]

    raise KeyError(href)


def _parse_ncx(data: bytes, base_dir: str) -> list[NavPoint]:
    root = ET.fromstring(data)
    points: list[NavPoint] = []

    def walk(el: ET.Element, level: int) -> None:
        for child in el:
            if _local_name(child.tag) != "navPoint":
                continue
            label = ""
            href = ""
            anchor: str | None = None
            play_order = child.attrib.get("playOrder")
            # Collect label/content regardless of sibling order — some
            # producers emit <content> before <navLabel>.
            for sub in child:
                local = _local_name(sub.tag)
                if local == "navLabel":
                    for text_el in sub:
                        if _local_name(text_el.tag) == "text":
                            label = (text_el.text or "").strip()
                            break
                elif local == "content":
                    src = sub.attrib.get("src", "")
                    href_part, _, frag = src.partition("#")
                    href = _resolve_href(base_dir, href_part)
                    anchor = unquote(frag) if frag else None
            if href:
                points.append(
                    NavPoint(
                        label=label,
                        href=href,
                        anchor=anchor,
                        play_order=int(play_order) if play_order and play_order.isdigit() else None,
                        level=level,
                        source="ncx",
                    )
                )
            walk(child, level + 1)

    nav_map = None
    for el in root.iter():
        if _local_name(el.tag) == "navMap":
            nav_map = el
            break
    if nav_map is not None:
        walk(nav_map, 0)
    return points


def _classify_nav_bucket(epub_type: str, role: str = "") -> str:
    """Classify a ``<nav>`` element's ``epub:type``/``role`` into a bucket.

    Returns ``"toc"``, ``"landmarks"``, or ``"skip"``. Page-list / list-of-
    tables / list-of-illustrations navs are structurally different from the
    reading-order TOC and must not be merged into it. An untyped ``<nav>``
    (technically invalid EPUB 3, but seen in the wild) defaults to ``"toc"``
    to preserve prior lenient behavior.
    """
    tokens = f"{epub_type} {role}".lower().split()
    if not tokens:
        return "toc"
    if any("landmarks" in t for t in tokens):
        return "landmarks"
    if any("toc" in t for t in tokens):
        return "toc"
    if any(t in {"page-list", "lot", "loi"} for t in tokens):
        return "skip"
    return "skip"


def _parse_nav_document(data: bytes, base_dir: str) -> tuple[list[NavPoint], list[NavPoint]]:
    root = ET.fromstring(data)
    toc_points: list[NavPoint] = []
    landmarks: list[NavPoint] = []

    def extract_list(ol: ET.Element, level: int, bucket: list[NavPoint], source: str) -> None:
        for li in ol:
            if _local_name(li.tag) != "li":
                continue
            nested_ols: list[ET.Element] = []
            for child in li:
                local = _local_name(child.tag)
                if local == "a":
                    label = "".join(child.itertext()).strip()
                    src = child.attrib.get("href", "")
                    href_part, _, frag = src.partition("#")
                    href = _resolve_href(base_dir, href_part)
                    anchor = unquote(frag) if frag else None
                    bucket.append(
                        NavPoint(
                            label=label,
                            href=href,
                            anchor=anchor,
                            level=level,
                            source=source,
                        )
                    )
                elif local == "ol":
                    nested_ols.append(child)
                elif local == "span":
                    # EPUB 3 allows a non-linking label wrapper around a nested
                    # list (e.g. a Part heading). No nav point is emitted for
                    # the span itself; nested ols are still walked below.
                    pass
            # Walk nested lists once — previously a second pass re-walked every
            # ol and duplicated TOC entries for <li><ol>…</ol></li> structures.
            for nested in nested_ols:
                extract_list(nested, level + 1, bucket, source)

    for nav in root.iter():
        if _local_name(nav.tag) != "nav":
            continue
        epub_type = nav.attrib.get("{http://www.idpf.org/2007/ops}type") or nav.attrib.get(
            "epub:type", ""
        )
        role = nav.attrib.get("role", "")
        ol = None
        for child in nav:
            if _local_name(child.tag) == "ol":
                ol = child
                break
        if ol is None:
            continue
        bucket_kind = _classify_nav_bucket(epub_type, role)
        if bucket_kind == "landmarks":
            extract_list(ol, 0, landmarks, "landmarks")
        elif bucket_kind == "toc":
            extract_list(ol, 0, toc_points, "nav")
        # "skip" (page-list/lot/loi/other) intentionally left out of both
        # buckets so they don't pollute reading-order TOC evidence.

    return toc_points, landmarks
