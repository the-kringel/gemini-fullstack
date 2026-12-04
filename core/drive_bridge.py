"""Bridge helpers for AI Studio Web, Gemini Notebook, Google Docs plans, and Sheets Run Cards."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import get_fullstack_home, load_settings, slugify
from core.linter import (
    ensure_frontmatter,
    format_timestamp_suffix,
    parse_frontmatter,
    validate_plan_content,
)
from core.run_cards import validate_run_card


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_write_text(path: Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _non_colliding_path(base_dir: Path, stem: str, suffix: str = ".md") -> Path:
    candidate = base_dir / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate
    counter = 2
    while True:
        numbered = base_dir / f"{stem}-{counter}{suffix}"
        if not numbered.exists():
            return numbered
        counter += 1


def _render_context_sections(context_files: list[Path] | None) -> list[str]:
    if not context_files:
        return []
    sections: list[str] = ["## Attached Context", ""]
    for raw_path in context_files:
        file_path = Path(raw_path)
        text = file_path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
        ext = file_path.suffix.lstrip(".").lower()
        fence_lang = ext if ext.isalnum() else ""
        sections.append(f"### `{file_path.name}`")
        sections.append("")
        sections.append(f"````{fence_lang}")
        sections.append(text)
        sections.append("````")
        sections.append("")
    return sections


def prepare_aistudio_web_packet(
    project: str,
    title: str,
    prompt: str,
    *,
    context_files: list[Path] | None = None,
    out_dir: Path | None = None,
    task_type: str = "general",
) -> dict[str, Any]:
    """Build and write a secret-scanned Markdown offload packet for AI Studio Web."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")

    project_slug = slugify(project, field_name="project")
    title_slug = slugify(title, field_name="title")
    settings = load_settings()
    drive_folder = str(settings.get("drive_handoff_folder") or "AGY-Handoff").strip("/")
    hub_repo = settings.get("hub_repo") or "<owner>/<hub-repo>"

    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else get_fullstack_home() / "offloads" / project_slug
    )
    ts_suffix = format_timestamp_suffix()
    out_path = _non_colliding_path(target_dir, f"ai-studio-{title_slug}{ts_suffix}", ".md")

    lines = [
        f"# AI Studio Web Offload: {title.strip()}",
        "",
        "## Instructions for AI Studio Web",
        "",
        "1. Open [Google AI Studio](https://aistudio.google.com/) and select your target Gemini model.",
        "2. Paste or upload this packet as the prompt/context bundle.",
        "3. Ask the model to return a clean Markdown plan starting with YAML frontmatter:",
        f"   - `project: {project_slug}`",
        f"   - `title: {title.strip()}`",
        "   - `status: approved` (or `draft` if still iterating)",
        "",
        "## Prompt",
        "",
        prompt.strip(),
        "",
    ]

    lines.extend(_render_context_sections(context_files))

    lines.extend(
        [
            "## Return-to-Loop Handoff Instructions",
            "",
            "- **GitHub Hub (Mode 1A)**: Commit the resulting Markdown plan to "
            f"`{hub_repo}` at `projects/{project_slug}/inbox/{title_slug}.md` with `status: approved`, "
            "then run `python fullstack.py pull`.",
            "- **Google Drive (Mode 1B)**: Save or export the resulting plan as a Google Doc or "
            f"Markdown file inside Drive folder `{drive_folder}/{project_slug}/`, then normalize "
            "and pull it back into your local handoffs directory.",
            "",
        ]
    )

    body = "\n".join(lines)
    content = ensure_frontmatter(
        body,
        {
            "project": project_slug,
            "title": title.strip(),
            "target": "ai-studio-web",
            "task_type": str(task_type or "general").strip(),
            "created": _utc_now_iso(),
        },
    )

    validate_plan_content(content)
    _atomic_write_text(out_path, content)

    return {
        "path": str(out_path),
        "filename": out_path.name,
        "project": project_slug,
        "title": title.strip(),
        "task_type": str(task_type or "general").strip(),
        "bytes": len(content.encode("utf-8")),
        "content": content,
    }


def prepare_notebook_source_packet(
    project: str,
    title: str,
    body: str,
    *,
    context_files: list[Path] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build and write a clean Markdown source packet ready for Gemini Notebook / notebook-mcp-proxy."""
    if not isinstance(body, str) or not body.strip():
        raise ValueError("body must be a non-empty string")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")

    project_slug = slugify(project, field_name="project")
    title_slug = slugify(title, field_name="title")
    target_dir = (
        Path(out_dir)
        if out_dir is not None
        else get_fullstack_home() / "offloads" / project_slug
    )
    ts_suffix = format_timestamp_suffix()
    out_path = _non_colliding_path(target_dir, f"notebook-{title_slug}{ts_suffix}", ".md")

    lines = [
        f"# {title.strip()}",
        "",
        f"> Project: `{project_slug}` | Target: Gemini Notebook (`notebook.google.com` / `notebook-mcp-proxy`)",
        "",
        body.strip(),
        "",
    ]
    lines.extend(_render_context_sections(context_files))

    content = ensure_frontmatter(
        "\n".join(lines),
        {
            "project": project_slug,
            "title": title.strip(),
            "target": "gemini-notebook",
            "created": _utc_now_iso(),
        },
    )

    validate_plan_content(content)
    _atomic_write_text(out_path, content)

    return {
        "path": str(out_path),
        "filename": out_path.name,
        "project": project_slug,
        "title": title.strip(),
        "bytes": len(content.encode("utf-8")),
        "content": content,
    }


def normalize_drive_doc_plan(
    raw_markdown: str,
    *,
    project: str,
    title: str,
    status: str = "approved",
) -> str:
    """Normalize frontmatter and enforce secret/size linting on an exported Google Docs plan."""
    if not isinstance(raw_markdown, str) or not raw_markdown.strip():
        raise ValueError("raw_markdown must be a non-empty string")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")

    project_slug = slugify(project, field_name="project")
    cleaned = raw_markdown.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    existing_meta, _ = parse_frontmatter(cleaned)

    now_iso = _utc_now_iso()
    fields: dict[str, str] = {
        "project": project_slug,
        "title": title.strip(),
        "status": str(status).strip() or "approved",
        "source": existing_meta.get("source") or "google-drive",
        "created": existing_meta.get("created") or now_iso,
        "updated": now_iso,
    }

    normalized = ensure_frontmatter(cleaned, fields)
    if not normalized.endswith("\n"):
        normalized += "\n"
    validate_plan_content(normalized)
    return normalized


def format_sheets_runcard_row(card: dict[str, Any]) -> list[str]:
    """Format a validated Run Card into a flat 9-column Google Sheets string row.

    Column order:
    [created_at, project, run_id, kind, gpu, elapsed_sec, metrics_json, drive_url_or_path, notes]
    """
    validated = validate_run_card(card)
    elapsed = validated.get("elapsed_sec")
    elapsed_str = "" if elapsed is None else str(elapsed)
    metrics_json = json.dumps(validated["metrics"], sort_keys=True, separators=(",", ":"))
    drive_ref = str(validated.get("drive_url") or validated.get("drive_path") or "")

    return [
        str(validated["created_at"]),
        str(validated["project"]),
        str(validated["run_id"]),
        str(validated["kind"]),
        str(validated.get("gpu") or ""),
        elapsed_str,
        metrics_json,
        drive_ref,
        str(validated.get("notes") or ""),
    ]
