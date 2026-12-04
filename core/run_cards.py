"""Structured Run Cards for ML, Blender, Python, and offload executions."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from core.linter import MAX_RUN_CARD_BYTES, LintError, scan_secrets, validate_slug

VALID_KINDS = frozenset({"ml", "blender", "python", "offload"})

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")


class RunCardError(ValueError):
    """Raised when a Run Card payload violates schema, type, size, or secret rules."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_run_id(run_id: Any) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise RunCardError("run_id must be a non-empty string")
    cleaned = run_id.strip()
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned or not _RUN_ID_RE.match(cleaned):
        raise RunCardError(f"Invalid run_id: {run_id!r}")
    return cleaned


def _validate_artifacts(artifacts: Any) -> list[str]:
    if artifacts is None:
        return []
    if not isinstance(artifacts, list):
        raise RunCardError("artifacts must be a list of relative file names")
    cleaned_list: list[str] = []
    for item in artifacts:
        if not isinstance(item, str) or not item.strip():
            raise RunCardError(f"Artifact entry must be a non-empty string: {item!r}")
        raw = item.strip()
        if raw.startswith(("/", "\\")) or _DRIVE_LETTER_RE.match(raw):
            raise RunCardError(f"Artifact path must be relative, not absolute: {item!r}")
        if any(ord(ch) < 32 for ch in raw):
            raise RunCardError(f"Artifact path contains control characters: {item!r}")
        normalized = raw.replace("\\", "/")
        parts = PurePosixPath(normalized).parts
        if not parts or any(part in {"..", "."} for part in parts):
            raise RunCardError(f"Artifact path contains unsafe traversal segment: {item!r}")
        cleaned_list.append(normalized)
    return cleaned_list


def validate_run_card(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a Run Card dictionary."""
    if not isinstance(payload, dict):
        raise RunCardError("Run Card payload must be a dictionary")

    raw_project = payload.get("project")
    try:
        project = validate_slug(raw_project, field_name="project")  # type: ignore[arg-type]
    except LintError as exc:
        raise RunCardError(str(exc)) from exc

    run_id = _validate_run_id(payload.get("run_id"))

    kind = payload.get("kind", "python")
    if not isinstance(kind, str) or kind not in VALID_KINDS:
        raise RunCardError(
            f"Invalid kind {kind!r}; expected one of {sorted(VALID_KINDS)}"
        )

    raw_metrics = payload.get("metrics")
    if not isinstance(raw_metrics, dict):
        raise RunCardError("metrics must be a dictionary of finite numeric values")
    metrics: dict[str, int | float] = {}
    for key, value in raw_metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise RunCardError("Metric keys must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RunCardError(
                f"Metric {key!r} must be an int or float (bool is not allowed), got {type(value).__name__}"
            )
        if not math.isfinite(value):
            raise RunCardError(f"Metric {key!r} must be finite (got {value!r})")
        metrics[key.strip()] = value

    raw_gpu = payload.get("gpu")
    if raw_gpu is None:
        gpu: str | None = None
    elif isinstance(raw_gpu, str):
        gpu = raw_gpu.strip() or None
    else:
        raise RunCardError("gpu must be a string or None")

    raw_elapsed = payload.get("elapsed_sec")
    if raw_elapsed is None:
        elapsed_sec: float | None = None
    else:
        if isinstance(raw_elapsed, bool) or not isinstance(raw_elapsed, (int, float)):
            raise RunCardError("elapsed_sec must be a finite non-negative number or None")
        if not math.isfinite(raw_elapsed) or raw_elapsed < 0:
            raise RunCardError(f"elapsed_sec must be finite and >= 0 (got {raw_elapsed!r})")
        elapsed_sec = float(raw_elapsed)

    artifacts = _validate_artifacts(payload.get("artifacts"))

    raw_drive_url = payload.get("drive_url")
    if raw_drive_url is None or raw_drive_url == "":
        drive_url: str | None = None
    elif isinstance(raw_drive_url, str):
        stripped_url = raw_drive_url.strip()
        if not stripped_url.startswith("https://") or any(ch.isspace() for ch in stripped_url):
            raise RunCardError(
                f"drive_url must start with 'https://' and contain no whitespace: {raw_drive_url!r}"
            )
        drive_url = stripped_url
    else:
        raise RunCardError("drive_url must be a string or None")

    raw_drive_path = payload.get("drive_path")
    if raw_drive_path is None or raw_drive_path == "":
        drive_path: str | None = None
    elif isinstance(raw_drive_path, str):
        stripped_path = raw_drive_path.strip()
        if ".." in stripped_path:
            raise RunCardError(f"drive_path cannot contain '..': {raw_drive_path!r}")
        drive_path = stripped_path or None
    else:
        raise RunCardError("drive_path must be a string or None")

    raw_notes = payload.get("notes", "")
    if raw_notes is None:
        notes = ""
    elif isinstance(raw_notes, str):
        notes = raw_notes
    else:
        raise RunCardError("notes must be a string")

    raw_created_at = payload.get("created_at")
    if raw_created_at is None:
        created_at = _utc_now_iso()
    elif isinstance(raw_created_at, str) and raw_created_at.strip():
        created_at = raw_created_at.strip()
        try:
            datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise RunCardError(f"Invalid ISO-8601 created_at timestamp: {created_at!r}") from exc
    else:
        raise RunCardError("created_at must be a valid ISO-8601 timestamp string")

    normalized: dict[str, Any] = {
        "schema_version": 1,
        "project": project,
        "run_id": run_id,
        "kind": kind,
        "created_at": created_at,
        "metrics": metrics,
        "gpu": gpu,
        "elapsed_sec": elapsed_sec,
        "artifacts": artifacts,
        "drive_url": drive_url,
        "drive_path": drive_path,
        "notes": notes,
    }

    serialized = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
    byte_size = len(serialized.encode("utf-8"))
    if byte_size > MAX_RUN_CARD_BYTES:
        raise RunCardError(
            f"Run Card exceeds maximum size ({byte_size} > {MAX_RUN_CARD_BYTES} bytes)"
        )

    findings = scan_secrets(serialized)
    if findings:
        raise RunCardError(f"Secret(s) detected in Run Card: {', '.join(findings)}")

    return normalized


def build_run_card(
    project: str,
    run_id: str,
    metrics: dict[str, int | float],
    *,
    kind: str = "python",
    gpu: str | None = None,
    elapsed_sec: float | None = None,
    artifacts: list[str] | None = None,
    drive_url: str | None = None,
    drive_path: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Construct and validate a new Run Card."""
    payload: dict[str, Any] = {
        "project": project,
        "run_id": run_id,
        "kind": kind,
        "created_at": _utc_now_iso(),
        "metrics": metrics,
        "gpu": gpu,
        "elapsed_sec": elapsed_sec,
        "artifacts": artifacts if artifacts is not None else [],
        "drive_url": drive_url,
        "drive_path": drive_path,
        "notes": notes,
    }
    return validate_run_card(payload)


def run_card_filename(card: dict[str, Any]) -> str:
    """Return canonical '<YYYYMMDDTHHMMSSZ>-<run_id>.json' filename for a Run Card."""
    validated = validate_run_card(card)
    dt = datetime.fromisoformat(validated["created_at"].replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    ts_prefix = dt.strftime("%Y%m%dT%H%M%SZ")
    return f"{ts_prefix}-{validated['run_id']}.json"


def write_run_card_local(card: dict[str, Any], dest_dir: Path) -> Path:
    """Validate and atomically write a Run Card JSON file into dest_dir."""
    validated = validate_run_card(card)
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / run_card_filename(validated)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target_dir),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(validated, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target
