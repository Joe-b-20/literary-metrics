"""Structured errors for Book Analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AnalysisError(Exception):
    """Recoverable analysis failure with structured context."""

    book_id: str
    component: str
    message: str
    exception_type: str = "AnalysisError"
    continued: bool = True
    partial_outputs_valid: bool = True
    remediation: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.component}] {self.book_id}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractionError(Exception):
    """EPUB extraction failure."""

    book_id: str
    message: str
    component: str = "extraction"
    exception_type: str = "ExtractionError"
    continued: bool = True
    partial_outputs_valid: bool = False
    remediation: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"[{self.component}] {self.book_id}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConfigurationError(Exception):
    """Invalid configuration."""

    message: str

    def __str__(self) -> str:
        return self.message


def failure_record(
    book_id: str,
    component: str,
    exc: BaseException,
    *,
    continued: bool | None = None,
    partial_outputs_valid: bool | None = None,
    remediation: str | None = None,
) -> dict[str, Any]:
    """Build a structured failure dict for manifests and logs.

    When *exc* is an :class:`AnalysisError` or :class:`ExtractionError`, its
    message, validity flags, remediation, and details are preserved unless the
    caller explicitly overrides them (pass ``continued`` /
    ``partial_outputs_valid`` / ``remediation`` to override).
    """
    if isinstance(exc, (AnalysisError, ExtractionError)):
        rec: dict[str, Any] = {
            "book_id": book_id,
            "component": component,
            "exception_type": type(exc).__name__,
            "message": exc.message,
            "continued": exc.continued if continued is None else continued,
            "partial_outputs_valid": (
                exc.partial_outputs_valid
                if partial_outputs_valid is None
                else partial_outputs_valid
            ),
            "remediation": exc.remediation if remediation is None else remediation,
        }
        if exc.details:
            rec["details"] = dict(exc.details)
        return rec

    return {
        "book_id": book_id,
        "component": component,
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "continued": True if continued is None else continued,
        "partial_outputs_valid": True if partial_outputs_valid is None else partial_outputs_valid,
        "remediation": remediation,
    }
