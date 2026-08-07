"""XHTML/HTML text extraction that preserves literary structure.

Priorities:

* never merge words or drop spaces around removed tags
* preserve paragraphs, dialogue, headings, poetry line breaks
* strip scripts/styles/hidden chrome
* retain image alt text as metadata
* keep visible link text while removing hyperlinks
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

logger = logging.getLogger(__name__)

# Elements whose text content should never enter the literary stream.
_REMOVE_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "iframe",
        "object",
        "embed",
        "svg",
        "canvas",
        "template",
        "head",
        "meta",
        "link",
        "base",
    }
)

# Block-level elements that typically start a new paragraph / structural unit.
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "section",
        "article",
        "blockquote",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "figure",
        "figcaption",
        "aside",
        "header",
        "footer",
        "nav",
        "main",
        "dt",
        "dd",
    }
)

_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_POETRY_HINT_TAGS = frozenset({"pre", "verse", "poem"})
_SCENE_BREAK_RE = re.compile(r"^[\s*•·✽＊※✦✧#\-—–_]{1,20}$")

# Byte-order-marks that unambiguously identify an encoding. Order matters:
# the 4-byte UTF-32 marks must be checked before the 2-byte UTF-16 ones
# since a UTF-32LE BOM starts with the same two bytes as a UTF-16LE BOM.
_BOM_ENCODINGS: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xff\xfe", "utf-16"),
    (b"\xfe\xff", "utf-16"),
)
_XML_DECL_ENCODING_RE = re.compile(rb"<\?xml[^>]*\bencoding=[\"']([^\"']+)[\"']", re.IGNORECASE)
_META_CHARSET_RE = re.compile(
    rb"<meta[^>]+charset\s*=\s*[\"']?\s*([a-zA-Z0-9_\-]+)", re.IGNORECASE
)


@dataclass
class ExtractedBlock:
    """One structural text block extracted from XHTML."""

    text: str
    kind: str = "paragraph"  # paragraph | heading | poetry | scene_break | list_item
    heading_level: int | None = None
    is_dialogue: bool = False
    anchor_id: str | None = None
    images: list[dict[str, Any]] = field(default_factory=list)
    source_tag: str | None = None


@dataclass
class HtmlExtractionResult:
    """Full extraction result for one content document."""

    href: str
    blocks: list[ExtractedBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    title_hint: str | None = None
    encoding: str | None = None

    @property
    def text(self) -> str:
        """Joined preserved text with blank-line paragraph separators."""
        parts: list[str] = []
        for block in self.blocks:
            if block.kind == "poetry":
                parts.append(block.text)
            else:
                parts.append(block.text.strip())
        return "\n\n".join(p for p in parts if p)


def _declared_encoding(data: bytes) -> str | None:
    """Look for an encoding declared in the XML prolog or an HTML meta tag."""
    head = data[:4096]
    match = _XML_DECL_ENCODING_RE.search(head)
    if match:
        encoding = match.group(1).decode("ascii", errors="ignore").strip()
        if encoding:
            return encoding
    match = _META_CHARSET_RE.search(head)
    if match:
        encoding = match.group(1).decode("ascii", errors="ignore").strip()
        if encoding:
            return encoding
    return None


def _markup_preserved(data: bytes, text: str) -> bool:
    """Sanity check that a decode didn't mangle basic ``<``/``>`` markup.

    Charset sniffers can pick a technically-valid but wrong encoding for
    short or low-entropy byte strings (e.g. reading ASCII-ish HTML as
    UTF-16), which decodes without raising but scrambles every tag. Reject
    such guesses rather than trust them.
    """
    return not (b"<" in data and "<" not in text)


def _decode_html_bytes(data: bytes) -> tuple[str, str]:
    """Decode raw document bytes without blindly assuming UTF-8.

    Priority order: byte-order-mark, a declared XML/HTML encoding, strict
    UTF-8, optional third-party charset sniffing (if installed), and finally
    a permissive cp1252 fallback that never raises. Each candidate decode is
    checked with :func:`_markup_preserved` before being accepted.
    """
    for bom, encoding in _BOM_ENCODINGS:
        if data.startswith(bom):
            try:
                text = data.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                break
            if _markup_preserved(data, text):
                return text, encoding
            break

    declared = _declared_encoding(data)
    if declared:
        try:
            text = data.decode(declared)
            if _markup_preserved(data, text):
                return text, declared
        except (UnicodeDecodeError, LookupError):
            pass

    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    try:
        from charset_normalizer import from_bytes

        best = from_bytes(data).best()
        if best is not None:
            candidate = str(best)
            if _markup_preserved(data, candidate):
                return candidate, (best.encoding or "unknown") + " (guessed)"
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 — sniffing must never break extraction
        pass

    try:
        import chardet

        detected = chardet.detect(data)
        guessed = detected.get("encoding")
        if guessed:
            candidate = data.decode(guessed, errors="replace")
            if _markup_preserved(data, candidate):
                return candidate, f"{guessed} (guessed)"
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        pass

    return data.decode("cp1252", errors="replace"), "cp1252 (fallback, guessed)"


def extract_xhtml_text(
    html: str | bytes,
    *,
    href: str = "",
    parser: str = "lxml",
) -> HtmlExtractionResult:
    """Extract literary text blocks from an XHTML/HTML document.

    Parameters
    ----------
    html:
        Raw document bytes or Unicode string.
    href:
        Manifest href for provenance / logging.
    parser:
        BeautifulSoup parser. ``lxml`` is preferred; falls back to ``html.parser``.
    """
    result = HtmlExtractionResult(href=href)
    if html is None or html == b"" or html == "":
        result.warnings.append("Empty HTML payload.")
        return result

    if isinstance(html, bytes):
        html, encoding_used = _decode_html_bytes(html)
        result.encoding = encoding_used
        if "guessed" in encoding_used or "fallback" in encoding_used:
            result.warnings.append(f"Encoding guessed as {encoding_used}.")
        if "\ufffd" in html:
            result.warnings.append(
                f"Replacement characters present after decoding as {encoding_used}; "
                "source bytes may not match the detected encoding."
            )

    try:
        # Prefer XML parsing for XHTML; fall back to HTML for malformed markup.
        soup = BeautifulSoup(html, "lxml-xml")
        if soup.find() is None:
            soup = BeautifulSoup(html, "lxml")
    except Exception:
        try:
            soup = BeautifulSoup(html, parser)
        except Exception:
            logger.warning("lxml parse failed for %s; falling back to html.parser", href)
            soup = BeautifulSoup(html, "html.parser")
            result.warnings.append("Fell back to html.parser.")

    # Remove non-literary elements entirely.
    for tag_name in _REMOVE_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()

    # Remove elements explicitly marked as hidden navigation chrome.
    # Literary content that is merely collapsed (e.g. footnotes with
    # display:none) is preserved so chapter text is not silently dropped.
    for node in list(soup.find_all(True)):
        if not isinstance(node, Tag):
            continue
        style = (node.get("style") or "").lower().replace(" ", "")
        hidden = node.get("hidden") is not None
        aria_hidden = (node.get("aria-hidden") or "").lower() == "true"
        cls = " ".join(node.get("class") or []).lower()
        is_visually_hidden = (
            hidden
            or aria_hidden
            or "display:none" in style
            or "visibility:hidden" in style
        )
        if is_visually_hidden and _looks_like_nav_chrome(node, cls):
            node.decompose()

    body = soup.body or soup
    title_tag = soup.find("title")
    if title_tag and title_tag.get_text(strip=True):
        result.title_hint = title_tag.get_text(strip=True)

    result.blocks = _extract_blocks(body)
    # Drop empty blocks (image-only placeholders with no alt remain empty).
    result.blocks = [b for b in result.blocks if b.text and b.text.strip()]

    logger.debug(
        "Extracted %d blocks from %s (%d chars)",
        len(result.blocks),
        href or "<inline>",
        sum(len(b.text) for b in result.blocks),
    )
    return result


def _looks_like_nav_chrome(node: Tag, cls: str) -> bool:
    if node.name == "nav":
        return True
    hints = ("toc", "nav", "navigation", "skiplink", "skip-link", "page-break")
    return any(h in cls for h in hints)


def _extract_blocks(root: Tag) -> list[ExtractedBlock]:
    blocks: list[ExtractedBlock] = []
    # Prefer walking direct structural children of body; fall back to deep scan.
    candidates = list(root.children) if root.name else [root]

    # If body has mostly inline content, treat whole body as one unit stream.
    structural = [
        c
        for c in root.find_all(_BLOCK_TAGS | _HEADING_TAGS | {"br", "hr"}, recursive=False)
    ]
    if not structural:
        # Deep: find top-level-ish blocks.
        for el in root.find_all(
            ["p", "h1", "h2", "h3", "h4", "h5", "h6", "div", "pre", "li", "blockquote", "hr"]
        ):
            # Skip nested if parent is also a block we will process — handled by
            # only taking elements whose parent is not a paragraph-like block.
            parent = el.parent
            if parent and isinstance(parent, Tag) and parent.name in {
                "p",
                "h1",
                "h2",
                "h3",
                "h4",
                "h5",
                "h6",
                "li",
            }:
                continue
            block = _block_from_element(el)
            if block:
                blocks.append(block)
        if not blocks:
            text = _collect_text(root).strip()
            if text:
                blocks.append(
                    ExtractedBlock(
                        text=text,
                        kind="paragraph",
                        is_dialogue=_looks_like_dialogue(text),
                    )
                )
        return blocks

    for child in candidates:
        if isinstance(child, NavigableString):
            text = str(child).strip()
            if text:
                blocks.append(
                    ExtractedBlock(
                        text=text,
                        kind="paragraph",
                        is_dialogue=_looks_like_dialogue(text),
                    )
                )
            continue
        if not isinstance(child, Tag):
            continue
        if child.name in _REMOVE_TAGS:
            continue
        if child.name == "br":
            continue
        block = _block_from_element(child)
        if block:
            blocks.append(block)
        elif child.name in {"div", "section", "article", "main"}:
            # Recurse into containers that didn't form a single block. If the
            # container itself carries an id/name (a common anchor target for
            # nav/NCX links that point at a wrapping <div> rather than the
            # heading inside it), propagate it onto the first nested block so
            # anchor-based navigation can still resolve to a real block.
            nested = _extract_blocks(child)
            container_anchor = child.get("id") or child.get("name")
            if container_anchor and nested and not nested[0].anchor_id:
                nested[0].anchor_id = container_anchor
            blocks.extend(nested)

    return blocks


def _block_from_element(el: Tag) -> ExtractedBlock | None:
    name = (el.name or "").lower()
    anchor = el.get("id") or el.get("name")

    # Explicit scene-break markers (common between chapters/sections).
    if name == "hr":
        return ExtractedBlock(
            text="* * *",
            kind="scene_break",
            anchor_id=anchor,
            source_tag=name,
        )

    # Container elements with nested block children should be expanded by the
    # caller rather than flattened into a single mega-paragraph.
    if name in {"div", "section", "article", "main", "body", "aside"}:
        if _has_nested_blocks(el):
            return None

    images: list[dict[str, Any]] = []
    for img in el.find_all("img"):
        images.append(
            {
                "alt_text": img.get("alt"),
                "src": img.get("src"),
                "position_hint": f"inside_{name}" if name else None,
            }
        )

    if name in _HEADING_TAGS:
        text = _collect_text(el).strip()
        if not text:
            return None
        level = int(name[1])
        return ExtractedBlock(
            text=text,
            kind="heading",
            heading_level=level,
            anchor_id=anchor,
            images=images,
            source_tag=name,
        )

    if name in _POETRY_HINT_TAGS or _has_poetry_class(el):
        text = _collect_poetry_text(el)
        if not text.strip():
            return None
        return ExtractedBlock(
            text=text.rstrip("\n"),
            kind="poetry",
            anchor_id=anchor,
            images=images,
            source_tag=name,
        )

    # Block with only a horizontal rule / scene break marker.
    text = _collect_text(el).strip()
    if not text and images:
        # Image-only block: keep alt texts as a metadata-bearing placeholder paragraph.
        alts = [im["alt_text"] for im in images if im.get("alt_text")]
        if alts:
            return ExtractedBlock(
                text=" ".join(alts),
                kind="paragraph",
                anchor_id=anchor,
                images=images,
                source_tag=name,
            )
        return ExtractedBlock(
            text="",
            kind="paragraph",
            anchor_id=anchor,
            images=images,
            source_tag=name,
        )

    if not text:
        return None

    if _SCENE_BREAK_RE.match(text):
        return ExtractedBlock(
            text=text,
            kind="scene_break",
            anchor_id=anchor,
            images=images,
            source_tag=name,
        )

    kind = "list_item" if name == "li" else "paragraph"
    return ExtractedBlock(
        text=text,
        kind=kind,
        is_dialogue=_looks_like_dialogue(text),
        anchor_id=anchor,
        images=images,
        source_tag=name,
    )


def _has_nested_blocks(el: Tag) -> bool:
    """Return True when *el* contains paragraph/heading-like block children."""
    nested = el.find(
        ["p", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "li", "blockquote", "div", "section"],
        recursive=True,
    )
    # A lone wrapper around inline content is not "nested blocks".
    if nested is None:
        return False
    # If the only nested blocks are further empty wrappers, still recurse when
    # there is at least one <p> or heading.
    meaningful = el.find(["p", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "li", "blockquote"])
    return meaningful is not None


def _has_poetry_class(el: Tag) -> bool:
    cls = " ".join(el.get("class") or []).lower()
    return any(k in cls for k in ("poem", "poetry", "verse", "lyric"))


def _looks_like_dialogue(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    if stripped[0] in "\"“‘'":
        return True
    # Em-dash dialogue openings common in some locales.
    if stripped.startswith("—") or stripped.startswith("--"):
        return True
    return False


def _collect_text(node: Tag | NavigableString) -> str:
    """Collect visible text with careful spacing around inline tags."""
    if isinstance(node, NavigableString):
        return str(node)

    if not isinstance(node, Tag):
        return ""

    if node.name in _REMOVE_TAGS:
        return ""

    if node.name == "br":
        return "\n"

    if node.name == "img":
        alt = node.get("alt")
        return f" {alt} " if alt else " "

    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag):
            if child.name == "br":
                parts.append("\n")
            elif child.name in _REMOVE_TAGS:
                continue
            elif child.name == "img":
                alt = child.get("alt")
                parts.append(f" {alt} " if alt else " ")
            else:
                parts.append(_collect_text(child))

    joined = _smart_join(parts)
    return joined


def _collect_poetry_text(node: Tag) -> str:
    """Preserve meaningful line breaks for verse-like content."""
    # Convert <br> to newlines; keep single newlines between lines.
    pieces: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            pieces.append(str(child))
        elif isinstance(child, Tag):
            if child.name == "br":
                pieces.append("\n")
            elif child.name in {"div", "p", "span", "l", "lg"}:
                pieces.append(_collect_poetry_text(child))
                if child.name in {"div", "p", "l"}:
                    pieces.append("\n")
            else:
                pieces.append(_collect_text(child))
    text = _smart_join(pieces)
    # Normalize only trailing spaces per line; keep blank lines.
    lines = [ln.rstrip() for ln in text.splitlines()]
    return "\n".join(lines)


def _smart_join(parts: list[str]) -> str:
    """Join text fragments without merging words or inserting spurious spaces.

    BeautifulSoup often splits ``Hello <em>world</em>`` into ``Hello `` + ``world``.
    When markup omits spaces around inline tags (``across<em>x</em>tags``), insert
    a single space at word/word boundaries so words are not silently merged.
    """
    if not parts:
        return ""

    out_parts: list[str] = []
    for part in parts:
        if not part:
            continue
        if not out_parts:
            out_parts.append(part)
            continue
        prev = out_parts[-1]
        # Insert a space when two word characters would otherwise concatenate
        # across a removed/inline tag boundary.
        if prev and part and _is_word_char(prev[-1]) and _is_word_char(part[0]):
            out_parts.append(" ")
        out_parts.append(part)

    out = "".join(out_parts)
    # Replace non-breaking spaces with regular spaces (visible equivalent).
    out = out.replace("\u00a0", " ")
    # Collapse horizontal whitespace runs to a single space, preserve newlines.
    out = re.sub(r"[^\S\n]+", " ", out)
    # Remove spaces just before punctuation / just after opening quotes — but
    # only spaces that look accidental from tag removal (space before comma etc.).
    out = re.sub(r" +([.,;:!?%)\]}”’…])", r"\1", out)
    out = re.sub(r"([(\[{“‘]) +", r"\1", out)
    # Clean spaces around newlines.
    out = re.sub(r" *\n *", "\n", out)
    return out


def _is_word_char(ch: str) -> bool:
    """Return True if *ch* is a letter or digit (Unicode-aware)."""
    return ch.isalnum()
