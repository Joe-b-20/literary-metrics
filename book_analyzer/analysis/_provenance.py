"""Network-free provenance helpers for model-backed analyses.

Model-backed analyses (embeddings, emotions, POS/syntax, topics, entities)
should record *what actually produced them*: model identifier, resolvable
revision, installed package version, device, and key inference parameters
(batch size, truncation/chunking). Everything here reads only local
filesystem state (package metadata already installed in the environment,
and the local Hugging Face hub cache if present) — never the network — so
provenance capture never slows down or risks breaking a run.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from functools import lru_cache
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any


def package_version(dist_name: str) -> str | None:
    """Installed version of *dist_name*, or None if not installed/importable."""
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001
        return None


def package_versions(dist_names: Iterable[str]) -> dict[str, str | None]:
    """Map of installed package versions for the given distribution names."""
    return {name: package_version(name) for name in dist_names}


@lru_cache(maxsize=None)
def _hf_cache_dirs() -> tuple[Path, ...]:
    """Candidate local Hugging Face hub cache directories, most specific first."""
    dirs: list[Path] = []
    hub_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        dirs.append(Path(hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return tuple(out)


def resolve_hf_revision(model_name: str) -> str | None:
    """Best-effort local-only revision lookup for a Hugging Face model id.

    Reads the cached ``refs/main`` pointer (the resolved commit hash) from the
    local Hugging Face hub cache, falling back to the newest snapshot
    directory name (snapshot dirs are named by commit hash). Never touches
    the network: returns None when the model has not been downloaded locally
    or *model_name* is a local filesystem path rather than a hub id.
    """
    if not model_name:
        return None
    repo_dir_name = "models--" + model_name.replace("/", "--")
    for cache_dir in _hf_cache_dirs():
        candidate = cache_dir / repo_dir_name
        refs_dir = candidate / "refs"
        if refs_dir.is_dir():
            for ref_name in ("main", "master"):
                ref_file = refs_dir / ref_name
                try:
                    if ref_file.is_file():
                        rev = ref_file.read_text(encoding="utf-8").strip()
                        if rev:
                            return rev
                except OSError:
                    continue
        snapshots_dir = candidate / "snapshots"
        try:
            if snapshots_dir.is_dir():
                snaps = sorted(
                    (p for p in snapshots_dir.iterdir() if p.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if snaps:
                    return snaps[0].name
        except OSError:
            continue
    return None


def resolve_model_revision(model_name: str) -> str | None:
    """Resolve a cheap, local-only revision for *model_name* when possible.

    Handles local directory paths (reads ``config.json``'s ``_commit_hash``
    when present) and Hugging Face hub ids (via :func:`resolve_hf_revision`).
    Returns None rather than making any network request.
    """
    if not model_name:
        return None
    local_path = Path(model_name)
    if local_path.exists() and local_path.is_dir():
        config_path = local_path / "config.json"
        if config_path.is_file():
            try:
                import json

                data = json.loads(config_path.read_text(encoding="utf-8"))
                commit = data.get("_commit_hash")
                if commit:
                    return str(commit)
            except (OSError, ValueError):
                pass
        return None
    return resolve_hf_revision(model_name)


def model_provenance(
    *,
    model_name: str,
    device: str | None = None,
    packages: Iterable[str] = (),
    revision: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a standard provenance record without any network access.

    ``revision``, when omitted, is resolved cheaply via
    :func:`resolve_model_revision` (local cache / config only).
    """
    resolved_revision = revision if revision is not None else resolve_model_revision(model_name)
    return {
        "model_name": model_name,
        "model_revision": resolved_revision,
        "device": device,
        "package_versions": package_versions(packages),
        "inference_params": dict(params) if params else {},
    }
