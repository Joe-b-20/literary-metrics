#!/usr/bin/env python3
"""Thin entry point: ``python analyze_books.py``.

Delegates to the Typer CLI (default command: ``analyze``), including argv
normalization so flags like ``--input`` work without a subcommand.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from a raw checkout without installation.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from book_analyzer.cli import run  # noqa: E402


def main() -> None:
    run()


if __name__ == "__main__":
    main()
