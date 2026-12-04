"""Handoff directory hygiene: archival of old implemented plans, stale draft alerts, secret scans."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.linter import parse_frontmatter, safe_archive_path, scan_secrets


def _iter_active_markdown_files(handoffs_root: Path) -> list[Path]:
    """Collect active *.md files non-recursively per handoff directory, skipping old/."""
    if not handoffs_root.is_dir():
        return []

    found: list[Path] = []
    for entry in sorted(handoffs_root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() == ".md":
            found.append(entry)
        elif entry.is_dir() and entry.name.lower() != "old":
            for child in sorted(entry.iterdir(), key=lambda p: p.name.lower()):
                if child.is_file() and not child.name.startswith(".") and child.suffix.lower() == ".md":
                    found.append(child)
    return found


def run_hygiene(
    handoffs_root: Path,
    *,
    max_age_days: int = 14,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan active handoff directories non-recursively, archive old implemented files,
    flag stale drafts, and scan all active markdown files for leaked secrets.
    """
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, (int, float)) or max_age_days < 0:
        raise ValueError("max_age_days must be a non-negative number")

    root = Path(handoffs_root)
    now = datetime.now(timezone.utc)

    archived: list[dict[str, Any]] = []
    stale_drafts: list[dict[str, Any]] = []
    secret_findings: list[dict[str, Any]] = []

    active_files = _iter_active_markdown_files(root)

    for md_path in active_files:
        try:
            content = md_path.read_text(encoding="utf-8")
            mtime = datetime.fromtimestamp(md_path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            continue

        age_days = max(0.0, (now - mtime).total_seconds() / 86400.0)
        findings = scan_secrets(content)
        if findings:
            secret_findings.append(
                {
                    "path": str(md_path),
                    "findings": findings,
                }
            )

        meta, _ = parse_frontmatter(content)
        status = meta.get("status", "").strip().lower()

        if status == "implemented" and age_days > max_age_days:
            dest_path = safe_archive_path(md_path.parent, md_path.name)
            if not dry_run:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(md_path), str(dest_path))
            archived.append(
                {
                    "source": str(md_path),
                    "destination": str(dest_path),
                    "age_days": round(age_days, 2),
                }
            )
        elif status == "draft" and age_days > max_age_days:
            stale_drafts.append(
                {
                    "path": str(md_path),
                    "age_days": round(age_days, 2),
                }
            )

    return {
        "root": str(root),
        "scanned_files": len(active_files),
        "archived": archived,
        "stale_drafts": stale_drafts,
        "secret_findings": secret_findings,
        "dry_run": dry_run,
    }
