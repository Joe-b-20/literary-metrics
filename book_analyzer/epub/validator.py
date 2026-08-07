"""EPUB container validation: ZIP integrity, package document, DRM, etc."""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET

logger = logging.getLogger(__name__)

# Encryption.xml uses the Magenta/Adobe encryption namespace commonly.
ENCRYPTION_PATHS = (
    "META-INF/encryption.xml",
    "META-INF/rights.xml",
    "META-INF/license.lic",
)

# Font-only encryption (obfuscation, not content DRM). IDPF's algorithm is the
# only one we trust to reclassify an encryption.xml as non-DRM; anything else
# (including Adobe's ADEPT scheme) stays a possible-DRM error.
_FONT_OBFUSCATION_ALGORITHMS = frozenset({"http://www.idpf.org/2008/embedding"})
_FONT_EXTENSIONS = (".otf", ".ttf", ".woff", ".woff2", ".eot")
_CONTENT_EXTENSIONS = (".xhtml", ".html", ".htm", ".css", ".opf", ".ncx")
_ADOBE_DRM_HINTS = (b"ns.adobe.com/adept", b"adobe.com/adept")


@dataclass
class ValidationIssue:
    """A single validation finding."""

    code: str
    message: str
    severity: str = "error"  # error | warning | info
    details: dict = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Outcome of validating an EPUB file."""

    path: Path
    ok: bool
    issues: list[ValidationIssue] = field(default_factory=list)
    package_path: str | None = None
    is_zip: bool = False
    possibly_drm: bool = False

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]


def _zip_name_map(zf: zipfile.ZipFile) -> dict[str, str]:
    """Map lowercased ZIP entry names to their actual archive names."""
    lower_to_actual: dict[str, str] = {}
    for name in zf.namelist():
        lower_to_actual.setdefault(name.lower(), name)
    return lower_to_actual


def validate_epub(path: Path | str) -> ValidationResult:
    """Validate an EPUB container without fully parsing content documents.

    Checks performed:

    * file exists and is non-empty
    * valid ZIP archive
    * ``mimetype`` entry (warning if missing/incorrect)
    * ``META-INF/container.xml`` present and parseable
    * package (.opf) document referenced and present
    * encryption / rights files suggesting DRM
    """
    epub_path = Path(path).expanduser()
    result = ValidationResult(path=epub_path, ok=False)

    if not epub_path.exists():
        result.issues.append(
            ValidationIssue("missing_file", f"File does not exist: {epub_path}")
        )
        return result

    if not epub_path.is_file():
        result.issues.append(
            ValidationIssue("not_a_file", f"Path is not a file: {epub_path}")
        )
        return result

    if epub_path.stat().st_size == 0:
        result.issues.append(ValidationIssue("empty_file", "EPUB file is empty (0 bytes)."))
        return result

    if not zipfile.is_zipfile(epub_path):
        result.issues.append(
            ValidationIssue(
                "corrupt_zip",
                "File is not a valid ZIP archive (corrupt or not an EPUB).",
            )
        )
        return result

    result.is_zip = True

    try:
        with zipfile.ZipFile(epub_path, "r") as zf:
            _check_zip_integrity(zf, result)
            _check_mimetype(zf, result)
            _check_drm(zf, result)
            package_path = _check_container(zf, result)
            result.package_path = package_path
            if package_path:
                _check_package_present(zf, package_path, result)
    except zipfile.BadZipFile as exc:
        result.issues.append(
            ValidationIssue("corrupt_zip", f"Corrupt ZIP container: {exc}")
        )
        return result
    except Exception as exc:  # noqa: BLE001 — surface unexpected I/O as validation error
        logger.exception("Unexpected validation failure for %s", epub_path)
        result.issues.append(
            ValidationIssue("validation_exception", f"Validation failed: {exc}")
        )
        return result

    result.ok = not result.errors
    if result.ok:
        logger.info("Validated EPUB OK: %s", epub_path.name)
    else:
        logger.warning(
            "EPUB validation failed for %s: %s",
            epub_path.name,
            "; ".join(i.code for i in result.errors),
        )
    return result


def _check_zip_integrity(zf: zipfile.ZipFile, result: ValidationResult) -> None:
    bad = zf.testzip()
    if bad is not None:
        result.issues.append(
            ValidationIssue(
                "corrupt_zip_member",
                f"ZIP member failed CRC check: {bad}",
                details={"member": bad},
            )
        )


def _check_mimetype(zf: zipfile.ZipFile, result: ValidationResult) -> None:
    actual = _resolve_zip_member(zf, "mimetype")
    if actual is None:
        result.issues.append(
            ValidationIssue(
                "missing_mimetype",
                "Missing 'mimetype' entry (EPUB recommendation).",
                severity="warning",
            )
        )
        return
    try:
        raw = zf.read(actual).decode("ascii", errors="replace").strip()
    except Exception as exc:  # noqa: BLE001
        result.issues.append(
            ValidationIssue(
                "mimetype_unreadable",
                f"Could not read mimetype entry: {exc}",
                severity="warning",
            )
        )
        return
    if raw != "application/epub+zip":
        result.issues.append(
            ValidationIssue(
                "bad_mimetype",
                f"Unexpected mimetype value: {raw!r}",
                severity="warning",
                details={"mimetype": raw},
            )
        )


def _local_name(tag: str) -> str:
    if not tag:
        return tag
    idx = tag.rfind("}")
    return tag[idx + 1 :] if idx != -1 else tag


def _resource_extension_in(uri: str, extensions: tuple[str, ...]) -> bool:
    return uri.lower().split("?", 1)[0].endswith(extensions)


def _classify_encryption_xml(data: bytes) -> tuple[str, list[str]]:
    """Classify an ``encryption.xml`` payload as DRM or font-only obfuscation.

    Returns ``("font_obfuscation", uris)`` only when every ``EncryptedData``
    entry uses the IDPF font-obfuscation algorithm or points at a font file,
    and none look like content (xhtml/html/css/opf/ncx). Anything else —
    including unparseable XML, Adobe DRM hints, or content-shaped resources
    — is reported as ``("possible_drm", uris)``, matching the conservative
    behavior used before this classification existed.
    """
    if any(hint in data.lower() for hint in _ADOBE_DRM_HINTS):
        return "possible_drm", []

    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return "possible_drm", []

    uris: list[str] = []
    saw_entry = False
    all_font_like = True
    any_content_like = False
    for enc_el in root.iter():
        if _local_name(enc_el.tag) != "EncryptedData":
            continue
        saw_entry = True
        algorithm = ""
        uri = ""
        for child in enc_el.iter():
            name = _local_name(child.tag)
            if name == "EncryptionMethod":
                algorithm = child.attrib.get("Algorithm", "")
            elif name == "CipherReference":
                uri = child.attrib.get("URI", "")
        if uri:
            uris.append(uri)

        is_font_like = algorithm in _FONT_OBFUSCATION_ALGORITHMS or (
            bool(uri) and _resource_extension_in(uri, _FONT_EXTENSIONS)
        )
        is_content_like = bool(uri) and _resource_extension_in(uri, _CONTENT_EXTENSIONS)
        if is_content_like:
            any_content_like = True
        if not is_font_like:
            all_font_like = False

    if not saw_entry or any_content_like or not all_font_like:
        return "possible_drm", uris
    return "font_obfuscation", uris


def _check_drm(zf: zipfile.ZipFile, result: ValidationResult) -> None:
    # Case-insensitive lookup: some EPUB packagers vary META-INF casing.
    lower_to_actual = _zip_name_map(zf)

    for enc_path in ENCRYPTION_PATHS:
        actual_path = lower_to_actual.get(enc_path.lower())
        if actual_path is None:
            continue

        if enc_path.endswith("encryption.xml"):
            try:
                data = zf.read(actual_path)
            except Exception:  # noqa: BLE001
                data = b""
            classification, uris = _classify_encryption_xml(data)
            if classification == "font_obfuscation":
                result.issues.append(
                    ValidationIssue(
                        "font_obfuscation",
                        f"{actual_path} only encrypts embedded font resources "
                        "(IDPF font obfuscation); this is not content DRM.",
                        severity="warning",
                        details={"path": actual_path, "resources": uris},
                    )
                )
                continue
            result.possibly_drm = True
            result.issues.append(
                ValidationIssue(
                    "possible_drm",
                    f"Found {actual_path}; the EPUB may be encrypted or DRM-protected.",
                    severity="error",
                    details={"path": actual_path, "resources": uris},
                )
            )
        else:
            result.possibly_drm = True
            result.issues.append(
                ValidationIssue(
                    "possible_drm",
                    f"Found {actual_path}; the EPUB may be encrypted or DRM-protected.",
                    severity="error",
                    details={"path": actual_path},
                )
            )


def _strip_dot_slash(path: str) -> str:
    """Remove leading ``./`` segments without treating ``.``/``/`` as a char class."""
    while path.startswith("./"):
        path = path[2:]
    return path


def _resolve_zip_member(zf: zipfile.ZipFile, *candidates: str) -> str | None:
    """Resolve a logical ZIP path to an actual member name.

    Tries exact match, ``./``-stripped forms, URL-decoding, and finally a
    case-insensitive lookup. Returns the archive's real member name, or
    ``None`` if nothing matches.
    """
    names = set(zf.namelist())
    lower_map = _zip_name_map(zf)
    tried: list[str] = []
    for raw in candidates:
        if not raw:
            continue
        decoded = unquote(raw)
        variants = (
            raw,
            _strip_dot_slash(raw),
            decoded,
            _strip_dot_slash(decoded),
        )
        for cand in variants:
            if not cand or cand in tried:
                continue
            tried.append(cand)
            if cand in names:
                return cand
            hit = lower_map.get(cand.lower())
            if hit is not None:
                return hit
    return None


def _check_container(zf: zipfile.ZipFile, result: ValidationResult) -> str | None:
    container_name = _resolve_zip_member(zf, "META-INF/container.xml")
    if container_name is None:
        result.issues.append(
            ValidationIssue(
                "missing_container",
                "Missing META-INF/container.xml (no package document locator).",
            )
        )
        return None
    try:
        data = zf.read(container_name)
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        result.issues.append(
            ValidationIssue(
                "malformed_container",
                f"META-INF/container.xml is malformed XML: {exc}",
            )
        )
        return None
    except Exception as exc:  # noqa: BLE001
        result.issues.append(
            ValidationIssue(
                "container_unreadable",
                f"Could not read container.xml: {exc}",
            )
        )
        return None

    # Prefer namespaced lookup; fall back to local-name scan.
    rootfiles = root.findall(".//{urn:oasis:names:tc:opendocument:xmlns:container}rootfile")
    if not rootfiles:
        rootfiles = [el for el in root.iter() if _local_name(el.tag) == "rootfile"]
    if not rootfiles:
        result.issues.append(
            ValidationIssue(
                "missing_package",
                "container.xml has no rootfile entry pointing to a package document.",
            )
        )
        return None

    full_path = rootfiles[0].attrib.get("full-path")
    if not full_path:
        result.issues.append(
            ValidationIssue(
                "missing_package",
                "rootfile entry is missing the full-path attribute.",
            )
        )
        return None
    # Decode percent-encoding and drop leading ``./`` so downstream ZIP
    # lookups match real archive members (``./OEBPS/content.opf`` is common).
    decoded = unquote(full_path)
    return _strip_dot_slash(decoded) or decoded


def _check_package_present(
    zf: zipfile.ZipFile, package_path: str, result: ValidationResult
) -> None:
    resolved = _resolve_zip_member(zf, package_path)
    if resolved is None:
        result.issues.append(
            ValidationIssue(
                "missing_package",
                f"Package document not found in ZIP: {package_path}",
                details={"package_path": package_path},
            )
        )
        return
    if resolved != package_path:
        package_path = resolved
        result.package_path = package_path

    try:
        data = zf.read(package_path)
        ET.fromstring(data)
    except ET.ParseError as exc:
        result.issues.append(
            ValidationIssue(
                "malformed_package",
                f"Package document is malformed XML: {exc}",
                details={"package_path": package_path},
            )
        )
    except Exception as exc:  # noqa: BLE001
        result.issues.append(
            ValidationIssue(
                "package_unreadable",
                f"Could not read package document: {exc}",
                details={"package_path": package_path},
            )
        )
