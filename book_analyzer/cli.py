# ruff: noqa: B008
"""Typer CLI for Book Analyzer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from book_analyzer import __schema_version__, __version__
from book_analyzer.errors import ConfigurationError
from book_analyzer.logging_utils import setup_logging

cli = typer.Typer(
    name="book-analyzer",
    help="Local-first EPUB structural and stylistic analysis.",
    add_completion=False,
    no_args_is_help=False,
    invoke_without_command=True,
)
console = Console(stderr=True)

DEFAULT_INPUT_NAMES = ("epub_books", "books", "epubs")
_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def discover_input_dir(cwd: Path | None = None, explicit: Path | None = None) -> Path:
    """Locate an EPUB input directory.

    Preference order: explicit path → epub_books/ → books/ → epubs/ near cwd
    (and nearby parents for repo-root convenience).
    """
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if not path.is_dir():
            raise typer.BadParameter(f"Input directory does not exist: {path}")
        return path

    cwd = (cwd or Path.cwd()).resolve()
    search_roots = [cwd, *cwd.parents[:3]]
    for root in search_roots:
        for name in DEFAULT_INPUT_NAMES:
            candidate = root / name
            if candidate.is_dir():
                return candidate
    raise typer.BadParameter(
        "Could not auto-discover an EPUB folder. "
        f"Looked for {', '.join(DEFAULT_INPUT_NAMES)} near {cwd}. "
        "Pass --input PATH."
    )


def discover_epubs(input_dir: Path, *, recursive: bool = True) -> list[Path]:
    """Find ``.epub`` files (case-insensitive suffix) under *input_dir*."""
    from book_analyzer.epub.discovery import discover_epubs as _discover

    return _discover(input_dir, recursive=recursive)


def _default_output(cwd: Path | None = None) -> Path:
    return ((cwd or Path.cwd()) / "outputs").resolve()


def _resolve_config_file(explicit: Path | None, *, near: Path | None = None) -> Path | None:
    """Return an existing config.yaml path, or None to use built-in defaults."""
    from book_analyzer.config import resolve_config_path

    roots: list[Path] | None = None
    if explicit is None and near is not None:
        near = near.resolve()
        roots = [near, near.parent, Path.cwd().resolve(), *Path.cwd().resolve().parents[:3]]
    return resolve_config_path(explicit, search_roots=roots)


def _normalize_log_level(level: str) -> str:
    normalized = (level or "INFO").strip().upper()
    if normalized not in _VALID_LOG_LEVELS:
        raise typer.BadParameter(
            f"Invalid log level {level!r}; expected one of {', '.join(sorted(_VALID_LOG_LEVELS))}."
        )
    return normalized


@cli.callback()
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    if version:
        console.print(f"book-analyzer {__version__} (schema {__schema_version__})")
        raise typer.Exit(0)
    # Default command: analyze with no args
    if ctx.invoked_subcommand is None:
        ctx.invoke(analyze)


@cli.command("analyze")
def analyze(
    input_dir: Path | None = typer.Option(
        None,
        "--input",
        "-i",
        help="Directory containing EPUB files (auto-discovers epub_books/, books/, epubs/).",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory (default: ./outputs).",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Skip books already analyzed with matching cache keys.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Reanalyze even when cached artifacts exist.",
    ),
    book: list[str] | None = typer.Option(
        None,
        "--book",
        "-b",
        help="Limit to one or more book identifiers or EPUB path stems (repeatable).",
    ),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional YAML configuration file (default: ./config.yaml when present).",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level."),
    rebuild_reports: bool = typer.Option(
        False,
        "--rebuild-reports/--no-rebuild-reports",
        help=(
            "After analyze, rebuild all book HTML reports again from artifacts. "
            "Default off — BOOK_REPORT/CORPUS_REPORT stages already write reports; "
            "use `book-analyzer report --rebuild` for an explicit rebuild."
        ),
    ),
) -> None:
    """Discover EPUBs, analyze them, and generate reports."""
    try:
        level = _normalize_log_level(log_level)
    except typer.BadParameter as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    setup_logging(level)

    try:
        in_dir = discover_input_dir(explicit=input_dir)
    except typer.BadParameter as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    out_dir = (output_dir or _default_output()).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        config_path = _resolve_config_file(config, near=out_dir.parent)
    except ConfigurationError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    try:
        from book_analyzer.config import load_config

        cfg = load_config(
            config_path,
            overrides={
                "output": {"dir": str(out_dir)},
                "discovery": {"input_dir": str(in_dir)},
                "logging": {"level": level},
            },
        )
    except ConfigurationError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    # Honor config discovery.recursive; patterns are applied by filesystem discovery.
    try:
        epubs = discover_epubs(in_dir, recursive=cfg.discovery.recursive)
    except (FileNotFoundError, NotADirectoryError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    # Book filtering is case-insensitive and happens in the runner only.
    # Pre-filtering here caused silent zero-book runs when casing disagreed.

    console.print(f"[bold]Book Analyzer[/bold] {__version__}")
    if config_path is not None:
        console.print(f"Config: {config_path}")
    console.print(f"Input:  {in_dir}")
    console.print(f"Output: {out_dir}")
    console.print(f"EPUBs:  {len(epubs)}" + (f" (filter: {book})" if book else ""))
    if resume:
        console.print("Mode:   resume")
    if force:
        console.print("Mode:   force")

    if not epubs:
        console.print("[yellow]No EPUB files found.[/yellow]")
        raise typer.Exit(1)

    run_fn = _resolve_pipeline()
    if run_fn is None:
        console.print(
            "[red]Analysis pipeline could not be imported "
            "(expected book_analyzer.pipeline.run_corpus).[/red]"
        )
        raise typer.Exit(2)

    try:
        summary = run_fn(
            epubs=epubs,
            input_dir=in_dir,
            output_dir=out_dir,
            resume=resume,
            force=force,
            book_filters=book,
            config=cfg,
        )
    except ConfigurationError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc
    except Exception as exc:
        from book_analyzer.pipeline.runner import BookFilterError

        if isinstance(exc, BookFilterError) or (
            isinstance(exc, ValueError) and "No books matched filter" in str(exc)
        ):
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2) from exc
        raise

    if rebuild_reports:
        try:
            from book_analyzer.reporting import rebuild_reports_from_outputs

            report_info = rebuild_reports_from_outputs(
                out_dir,
                book_ids=None,
                smoothing_window=cfg.smoothing.window,
                include_plotlyjs=cfg.report.include_plotlyjs,
            )
            summary = dict(summary or {})
            summary["reports_rebuilt"] = report_info.get("rebuilt")
            summary["corpus_report"] = report_info.get("corpus")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]Report rebuild skipped/failed: {exc}[/yellow]")

    _print_summary(summary)
    failures = int((summary or {}).get("n_failed") or 0)
    raise typer.Exit(1 if failures else 0)


@cli.command("report")
def report(
    output_dir: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Outputs directory containing books/ and corpus/ (default: ./outputs).",
    ),
    rebuild: bool = typer.Option(
        True,
        "--rebuild/--no-rebuild",
        help="Rebuild HTML and written reports from saved analysis artifacts.",
    ),
    book: list[str] | None = typer.Option(
        None,
        "--book",
        "-b",
        help="Limit rebuild to specific book_id values.",
    ),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional YAML configuration file (default: ./config.yaml when present).",
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Rebuild human-facing reports from existing machine-readable outputs."""
    try:
        level = _normalize_log_level(log_level)
    except typer.BadParameter as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    setup_logging(level)
    out_dir = (output_dir or _default_output()).expanduser().resolve()
    if not out_dir.exists():
        console.print(f"[red]Output directory not found: {out_dir}[/red]")
        raise typer.Exit(2)
    if not rebuild:
        console.print("Nothing to do (--no-rebuild).")
        raise typer.Exit(0)

    from book_analyzer.config import load_config
    from book_analyzer.reporting import rebuild_reports_from_outputs

    try:
        config_path = _resolve_config_file(config, near=out_dir.parent)
        cfg = load_config(config_path)
    except ConfigurationError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc

    info = rebuild_reports_from_outputs(
        out_dir,
        book_ids=book,
        smoothing_window=cfg.smoothing.window,
        include_plotlyjs=cfg.report.include_plotlyjs,
    )
    if info.get("error"):
        console.print(f"[red]{info['error']}[/red]")
        raise typer.Exit(1)
    console.print(f"Rebuilt reports for {len(info.get('rebuilt') or [])} book(s).")
    if info.get("corpus"):
        console.print(f"Corpus report: {info['corpus']}")


@cli.command("discover")
def discover(
    input_dir: Path | None = typer.Option(None, "--input", "-i"),
) -> None:
    """List EPUB files that would be analyzed."""
    try:
        in_dir = discover_input_dir(explicit=input_dir)
    except typer.BadParameter as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc
    try:
        epubs = discover_epubs(in_dir)
    except (FileNotFoundError, NotADirectoryError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc
    table = Table(title=f"EPUBs in {in_dir}")
    table.add_column("#", justify="right")
    table.add_column("Path")
    for i, path in enumerate(epubs, start=1):
        table.add_row(str(i), str(path))
    console.print(table)
    console.print(f"Total: {len(epubs)}")


@cli.command("validate")
def validate(
    output_dir: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Outputs directory to inspect (default: ./outputs).",
    ),
    book: list[str] | None = typer.Option(
        None,
        "--book",
        "-b",
        help="Limit the printed report to specific book_id(s) (repeatable). "
        "The full corpus is still scanned; this only filters display.",
    ),
) -> None:
    """Inspect existing outputs and report trust/quality issues.

    Never recomputes analyses — only reads what is already on disk (parquet,
    JSON, the DuckDB catalog when present) and writes/refreshes
    ``outputs/validation_summary.json``. Exits non-zero only when overall
    readiness is ``not_ready`` (hard integrity failure). ``ready_with_caveats``
    exits 0 but is reported clearly — caveats are not silent.
    """
    from book_analyzer.validation.summary import write_validation_summary

    out_dir = (output_dir or _default_output()).expanduser().resolve()
    if not out_dir.exists():
        console.print(f"[red]Output directory not found: {out_dir}[/red]")
        raise typer.Exit(2)

    summary = write_validation_summary(out_dir)
    _print_validation_summary(summary, book_filter=book)
    readiness = (summary.get("readiness") or {}).get("overall")
    if readiness is None:
        raise typer.Exit(0 if summary.get("trust_ready") else 1)
    raise typer.Exit(1 if readiness == "not_ready" else 0)


def _print_validation_summary(summary: dict[str, Any], *, book_filter: list[str] | None = None) -> None:
    wanted = {b.strip().lower() for b in (book_filter or []) if str(b).strip()}

    def _keep(entry: str) -> bool:
        if not wanted:
            return True
        return any(w in entry.lower() for w in wanted)

    overview = Table(title="Validation overview")
    overview.add_column("Metric")
    overview.add_column("Value")
    for key in ("books_discovered", "books_extracted", "books_with_reports"):
        overview.add_row(key, str(summary.get(key)))
    overview.add_row("trust_ready", str(summary.get("trust_ready")))
    readiness = summary.get("readiness") or {}
    overview.add_row("readiness", str(readiness.get("overall")))
    console.print(overview)
    if readiness.get("caveats"):
        console.print(
            Panel(
                "\n".join(
                    f"- [{c.get('scope')}] {c.get('code')}: {c.get('detail')}"
                    for c in readiness["caveats"][:30]
                ),
                title="[bold yellow]Readiness caveats[/bold yellow]",
                border_style="yellow",
            )
        )

    if summary.get("trust_blockers"):
        console.print(
            Panel(
                "\n".join(f"- {b}" for b in summary["trust_blockers"]),
                title="[bold red]Trust blockers[/bold red]",
                border_style="red",
            )
        )

    issues: dict[str, list[str]] = summary.get("issues") or {}
    section_titles = {
        "missing_artifacts": "Missing artifacts",
        "corrupt_artifacts": "Corrupt parquet/JSON",
        "invalid_ids_or_joins": "Invalid IDs / join failures",
        "missing_embeddings": "Missing/misaligned embeddings",
        "suspicious_extraction": "Suspicious extraction",
        "unavailable_analyses": "Unavailable/failed analyses",
        "stale_cache_hints": "Stale cache hints",
        "report_problems": "Report problems",
        "corpus_inconsistencies": "Corpus inconsistencies",
    }
    any_issue = False
    for key, title in section_titles.items():
        entries = [e for e in issues.get(key) or [] if _keep(e)]
        if not entries:
            continue
        any_issue = True
        table = Table(title=f"{title} ({len(entries)})")
        table.add_column("Detail")
        for entry in entries[:50]:
            table.add_row(entry)
        if len(entries) > 50:
            table.add_row(f"… and {len(entries) - 50} more (see validation_summary.json)")
        console.print(table)

    if not any_issue:
        console.print("[green]No issues found in the areas checked.[/green]")

    db = summary.get("database") or {}
    if db.get("present"):
        db_table = Table(title="Database (catalog.duckdb)")
        db_table.add_column("Table")
        db_table.add_column("Rows")
        for name, count in (db.get("tables") or {}).items():
            db_table.add_row(name, str(count))
        console.print(db_table)
    elif not wanted:
        console.print("[yellow]No catalog.duckdb found (catalog stage disabled or not yet run).[/yellow]")

    corpus = summary.get("corpus") or {}
    if corpus.get("axes") and not wanted:
        axes_table = Table(title="Corpus comparison axes")
        axes_table.add_column("Axis")
        axes_table.add_column("Books")
        axes_table.add_column("Off-diagonal non-NaN fraction")
        for axis, info in corpus["axes"].items():
            frac = info.get("off_diagonal_non_nan_fraction")
            axes_table.add_row(axis, str(info.get("n_books")), f"{frac:.3f}" if isinstance(frac, float) else "n/a")
        console.print(axes_table)

    for warning in summary.get("major_warnings") or []:
        console.print(f"[yellow]! {warning}[/yellow]")

    console.print(f"Full report: {Path(summary['output_dir']) / 'validation_summary.json'}")


def _resolve_pipeline():
    """Return a corpus runner if sibling agents have wired the pipeline."""
    candidates = [
        ("book_analyzer.pipeline", "run_corpus"),
        ("book_analyzer.pipeline", "analyze_corpus"),
        ("book_analyzer.pipeline.runner", "run_corpus"),
        ("book_analyzer.pipeline.runner", "analyze_corpus"),
    ]
    import importlib

    for mod_name, attr in candidates:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, attr, None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


def _print_summary(summary: dict[str, Any] | None) -> None:
    summary = summary or {}
    table = Table(title="Run summary")
    table.add_column("Metric")
    table.add_column("Value")
    for key in (
        "run_id",
        "status",
        "n_total",
        "n_succeeded",
        "n_failed",
        "n_discovered",
        "n_skipped",
        "output_dir",
        "corpus_report",
    ):
        if key in summary and summary[key] is not None:
            table.add_row(key, str(summary[key]))
    console.print(table)


_SUBCOMMANDS = {"analyze", "report", "discover", "validate"}


def _normalize_argv(argv: list[str] | None = None) -> list[str]:
    """Treat root options as ``analyze`` options when no subcommand is given.

    Enables ``python analyze_books.py --input DIR`` and ``book-analyzer --resume``.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return ["analyze"]
    if argv[0] in _SUBCOMMANDS or argv[0] in {"--help", "-h", "--version"}:
        return argv
    return ["analyze", *argv]


def run(argv: list[str] | None = None) -> None:
    """Invoke the Typer CLI with argv normalization."""
    cli(args=_normalize_argv(argv), prog_name="book-analyzer")


def app() -> None:
    """Console-script entry point: ``book-analyzer = book_analyzer.cli:app``."""
    run()


if __name__ == "__main__":
    run()
