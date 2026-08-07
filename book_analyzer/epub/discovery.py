"""Recursive discovery of EPUB files on the filesystem."""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _is_epub_file(path: Path) -> bool:
    """True when *path* is a readable file (or symlink-to-file) with an ``.epub`` suffix."""
    try:
        return path.suffix.lower() == ".epub" and path.is_file()
    except OSError:
        return False


def discover_epubs(
    root: Path | str,
    *,
    recursive: bool = True,
    follow_symlinks: bool = False,
) -> list[Path]:
    """Locate every ``.epub`` file under *root*.

    Parameters
    ----------
    root:
        Directory to search. Raises ``FileNotFoundError`` if missing.
    recursive:
        When True (default), walk the full tree. When False, only the top level.
    follow_symlinks:
        Whether to follow directory symlinks during recursion. Symlink-to-file
        EPUBs are always included when they resolve to a regular file.

    Returns
    -------
    list[Path]
        Absolute paths sorted by case-insensitive path string.
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"EPUB input directory does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"EPUB input path is not a directory: {root_path}")

    found: list[Path] = []
    if recursive:
        # os.walk (unlike Path.rglob("*.epub")) is case-insensitive on the
        # extension check and honors followlinks for directory symlinks.
        for dirpath, _dirnames, filenames in os.walk(
            root_path, followlinks=follow_symlinks, onerror=_walk_error
        ):
            for name in filenames:
                path = Path(dirpath) / name
                if _is_epub_file(path):
                    try:
                        found.append(path.resolve())
                    except OSError as exc:
                        logger.warning("Skipping unresolvable EPUB path %s: %s", path, exc)
    else:
        try:
            entries = list(root_path.iterdir())
        except OSError as exc:
            raise OSError(f"Cannot list EPUB input directory {root_path}: {exc}") from exc
        for path in entries:
            if _is_epub_file(path):
                try:
                    found.append(path.resolve())
                except OSError as exc:
                    logger.warning("Skipping unresolvable EPUB path %s: %s", path, exc)

    # Deduplicate while preserving sort order (symlinks to the same target collapse).
    unique = sorted(set(found), key=lambda p: str(p).lower())
    logger.info("Discovered %d EPUB file(s) under %s", len(unique), root_path)
    return unique


def _walk_error(exc: OSError) -> None:
    """Log permission / I/O errors during discovery without aborting the walk."""
    logger.warning("Skipping inaccessible path during EPUB discovery: %s", exc)


def default_epub_root(start: Path | str | None = None) -> Path | None:
    """Heuristic location of the project's ``epub_books`` directory.

    Searches *start* (default: cwd) and its parents for an ``epub_books`` folder.
    """
    current = Path(start or Path.cwd()).expanduser().resolve()
    for candidate in [current, *current.parents]:
        target = candidate / "epub_books"
        if target.is_dir():
            return target
    return None
