"""Persistent configuration, project registry, quota ledger, and telemetry."""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.linter import validate_slug, validate_tag

VALID_STOP_HOOK_MODES = frozenset({"advisory", "auto"})
VALID_MEMORY_MODES = frozenset({"markdown", "obsidian"})
VALID_HANDOFF_MODES = frozenset({"1A-github", "1B"})

DEFAULT_SETTINGS: dict[str, Any] = {
    "version": 1,
    "hub_repo": None,
    "hub_branch": "main",
    "handoff_mode": "1A-github",
    "drive_handoff_folder": "AGY-Handoff",
    "drive_ml_hub_folder": "ML-Hub",
    "memory_mode": "markdown",
    "handoffs_dir": None,
    "obsidian_vault": None,
    "stop_hook_mode": "advisory",
    "default_offload_provider": "auto",
    "daily_quota_soft_caps": {
        "gemini_cli": 900,
        "aistudio_api": 200,
    },
    "colab_bridge_path": str(
        Path.home()
        / ".gemini"
        / "config"
        / "plugins"
        / "colab-gpu-bridge"
        / "skills"
        / "colab-gpu-bridge"
        / "scripts"
        / "colab_bridge.py"
    ),
}

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_MAX_QUOTA_EVENTS = 50


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _atomic_write_json(path: Path, data: Any) -> Path:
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
            json.dump(data, handle, indent=2, ensure_ascii=False)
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


def _norm_path_key(path: str | Path) -> str:
    resolved = Path(path).expanduser().resolve()
    return os.path.normcase(os.path.normpath(str(resolved)))


def _validate_settings_values(settings: dict[str, Any]) -> None:
    stop_mode = settings.get("stop_hook_mode")
    if stop_mode not in VALID_STOP_HOOK_MODES:
        raise ValueError(
            f"Invalid stop_hook_mode {stop_mode!r}; expected one of {sorted(VALID_STOP_HOOK_MODES)}"
        )

    memory_mode = settings.get("memory_mode")
    if memory_mode not in VALID_MEMORY_MODES:
        raise ValueError(
            f"Invalid memory_mode {memory_mode!r}; expected one of {sorted(VALID_MEMORY_MODES)}"
        )

    handoff_mode = settings.get("handoff_mode")
    if handoff_mode not in VALID_HANDOFF_MODES:
        raise ValueError(
            f"Invalid handoff_mode {handoff_mode!r}; expected one of {sorted(VALID_HANDOFF_MODES)}"
        )

    caps = settings.get("daily_quota_soft_caps")
    if caps is not None:
        if not isinstance(caps, dict):
            raise ValueError("daily_quota_soft_caps must be a dictionary")
        for key, val in caps.items():
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(
                    f"daily_quota_soft_caps[{key!r}] must be a non-negative integer"
                )


def get_fullstack_home() -> Path:
    """Return the persistent state directory for gemini-fullstack."""
    override = os.environ.get("GEMINI_FULLSTACK_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gemini" / "fullstack"


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load settings.json merged onto DEFAULT_SETTINGS."""
    target = Path(path) if path is not None else get_fullstack_home() / "settings.json"
    merged = copy.deepcopy(DEFAULT_SETTINGS)

    if target.is_file():
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key, value in raw.items():
                if key == "daily_quota_soft_caps" and isinstance(value, dict):
                    merged["daily_quota_soft_caps"].update(value)
                else:
                    merged[key] = value

    if not merged.get("handoffs_dir"):
        merged["handoffs_dir"] = str(target.parent / "handoffs")

    return merged


def save_settings(settings: dict[str, Any], path: Path | None = None) -> Path:
    """Validate and atomically persist settings.json."""
    target = Path(path) if path is not None else get_fullstack_home() / "settings.json"
    merged = copy.deepcopy(DEFAULT_SETTINGS)
    for key, value in settings.items():
        if key == "daily_quota_soft_caps" and isinstance(value, dict):
            merged["daily_quota_soft_caps"].update(value)
        else:
            merged[key] = value
    if not merged.get("handoffs_dir"):
        merged["handoffs_dir"] = str(target.parent / "handoffs")

    _validate_settings_values(merged)
    return _atomic_write_json(target, merged)


def update_settings(path: Path | None = None, **kwargs: Any) -> dict[str, Any]:
    """Update selected settings keys, validate, persist atomically, and return result."""
    current = load_settings(path=path)
    for key, value in kwargs.items():
        if key == "daily_quota_soft_caps":
            if not isinstance(value, dict):
                raise ValueError("daily_quota_soft_caps must be a dictionary")
            merged_caps = dict(current.get("daily_quota_soft_caps", {}))
            merged_caps.update(value)
            current["daily_quota_soft_caps"] = merged_caps
        else:
            current[key] = value

    _validate_settings_values(current)
    save_settings(current, path=path)
    return current


def slugify(value: str, field_name: str = "value") -> str:
    """Convert arbitrary text to a validated lowercase hyphenated slug."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    collapsed = _SLUG_CLEAN_RE.sub("-", value.strip().lower()).strip("-")
    collapsed = collapsed[:64].rstrip("-")
    return validate_slug(collapsed, field_name=field_name)


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """Load projects.json registry, returning an empty v1 structure if absent."""
    target = Path(path) if path is not None else get_fullstack_home() / "projects.json"
    if not target.is_file():
        return {"version": 1, "projects": {}}

    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {"version": 1, "projects": {}}
    projects = raw.get("projects")
    if not isinstance(projects, dict):
        projects = {}
    return {
        "version": int(raw.get("version", 1)),
        "projects": projects,
    }


def save_registry(data: dict[str, Any], path: Path | None = None) -> Path:
    """Atomically persist projects.json."""
    target = Path(path) if path is not None else get_fullstack_home() / "projects.json"
    payload = {
        "version": int(data.get("version", 1)),
        "projects": dict(data.get("projects", {})),
    }
    return _atomic_write_json(target, payload)


def register_project(
    project: str,
    repo: str | Path,
    *,
    tag: str | None = None,
    handoff_mode: str | None = None,
    hub_repo: str | None = None,
    notebook_id: str | None = None,
    obsidian_vault: str | None = None,
    register_only: bool = False,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Register a project in projects.json and optionally initialize local handoff dirs."""
    slug = slugify(project, field_name="project")
    repo_path = Path(repo).expanduser().resolve()

    settings_path = (
        Path(registry_path).parent / "settings.json" if registry_path is not None else None
    )
    settings = load_settings(path=settings_path)

    effective_mode = handoff_mode or settings.get("handoff_mode", "1A-github")
    if effective_mode not in VALID_HANDOFF_MODES:
        raise ValueError(
            f"Invalid handoff_mode {effective_mode!r}; expected one of {sorted(VALID_HANDOFF_MODES)}"
        )

    effective_tag = validate_tag(tag) if tag is not None else f"#{slug}"
    effective_hub_repo = hub_repo if hub_repo is not None else settings.get("hub_repo")

    vault = obsidian_vault
    if vault is None and settings.get("memory_mode") == "obsidian":
        vault = settings.get("obsidian_vault")

    if vault:
        handoff_dir = Path(vault).expanduser().resolve() / "Handoffs" / slug
    else:
        handoff_dir = Path(settings["handoffs_dir"]) / slug

    docs_dir = repo_path / "docs"
    drive_root = str(settings.get("drive_handoff_folder") or "AGY-Handoff").strip("/")
    drive_folder = f"{drive_root}/{slug}"

    entry: dict[str, Any] = {
        "project": project,
        "slug": slug,
        "tag": effective_tag,
        "repo": str(repo_path),
        "handoff_dir": str(handoff_dir),
        "docs_dir": str(docs_dir),
        "handoff_mode": effective_mode,
        "hub_repo": effective_hub_repo,
        "notebook_id": notebook_id,
        "drive_folder": drive_folder,
        "updated_at": _utc_now_iso(),
    }

    if not register_only:
        (handoff_dir / "old").mkdir(parents=True, exist_ok=True)
        if repo_path.is_dir():
            ecosystem_payload = {
                "project": project,
                "slug": slug,
                "tag": effective_tag,
                "handoff_mode": effective_mode,
                "hub_repo": effective_hub_repo,
                "notebook_id": notebook_id,
                "drive_folder": drive_folder,
            }
            _atomic_write_json(repo_path / ".ecosystem.json", ecosystem_payload)

    registry = load_registry(path=registry_path)
    registry["projects"][slug] = entry
    save_registry(registry, path=registry_path)
    return entry


def find_project_for_path(
    cwd: str | Path, registry_path: Path | None = None
) -> dict[str, Any] | None:
    """Resolve the project entry for cwd (exact repo, ancestor dir, or .ecosystem.json)."""
    cwd_path = Path(cwd).expanduser().resolve()
    candidates = [cwd_path, *cwd_path.parents]

    registry = load_registry(path=registry_path)
    projects = registry.get("projects", {})

    repo_index: dict[str, dict[str, Any]] = {}
    for entry in projects.values():
        if not isinstance(entry, dict):
            continue
        repo_str = entry.get("repo")
        if repo_str:
            repo_index[_norm_path_key(repo_str)] = entry

    for candidate in candidates:
        matched = repo_index.get(_norm_path_key(candidate))
        if matched is not None:
            return matched

    settings_path = (
        Path(registry_path).parent / "settings.json" if registry_path is not None else None
    )
    for candidate in candidates:
        eco_file = candidate / ".ecosystem.json"
        if eco_file.is_file():
            try:
                raw = json.loads(eco_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            raw_slug = raw.get("slug") or raw.get("project")
            if not raw_slug:
                continue
            try:
                slug = slugify(str(raw_slug), field_name="slug")
            except ValueError:
                continue
            if slug in projects and isinstance(projects[slug], dict):
                return projects[slug]
            settings = load_settings(path=settings_path)
            return {
                "project": str(raw.get("project") or slug),
                "slug": slug,
                "tag": raw.get("tag") or f"#{slug}",
                "repo": str(candidate),
                "handoff_dir": str(Path(settings["handoffs_dir"]) / slug),
                "docs_dir": str(candidate / "docs"),
                "handoff_mode": raw.get("handoff_mode") or settings.get("handoff_mode", "1A-github"),
                "hub_repo": raw.get("hub_repo") if raw.get("hub_repo") is not None else settings.get("hub_repo"),
                "notebook_id": raw.get("notebook_id"),
                "drive_folder": raw.get("drive_folder")
                or f"{settings.get('drive_handoff_folder', 'AGY-Handoff')}/{slug}",
                "updated_at": raw.get("updated_at") or _utc_now_iso(),
            }

    return None


def _load_quota_ledger(ledger_path: Path, today: str) -> dict[str, Any]:
    if ledger_path.is_file():
        try:
            raw = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("date") == today:
                counts = raw.get("counts")
                events = raw.get("last_events")
                return {
                    "date": today,
                    "counts": dict(counts) if isinstance(counts, dict) else {},
                    "last_events": list(events) if isinstance(events, list) else [],
                }
        except (OSError, json.JSONDecodeError):
            pass
    return {"date": today, "counts": {}, "last_events": []}


def record_quota_event(
    provider: str,
    action: str,
    meta: dict[str, Any] | None = None,
    *,
    home: Path | None = None,
) -> dict[str, Any]:
    """Increment the daily UTC quota counter for provider and retain last 50 events."""
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("provider must be a non-empty string")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-empty string")

    base = Path(home) if home is not None else get_fullstack_home()
    ledger_path = base / "quota_ledger.json"
    today = _utc_today()

    ledger = _load_quota_ledger(ledger_path, today)
    counts = ledger["counts"]
    counts[provider] = int(counts.get(provider, 0)) + 1

    event = {
        "ts": _utc_now_iso(),
        "provider": provider,
        "action": action,
        "meta": dict(meta) if meta else {},
    }
    events = ledger["last_events"]
    events.append(event)
    ledger["last_events"] = events[-_MAX_QUOTA_EVENTS:]

    _atomic_write_json(ledger_path, ledger)
    return ledger


def get_quota_summary(home: Path | None = None) -> dict[str, Any]:
    """Return today's UTC quota counts, soft caps, remaining allowance, and recent events."""
    base = Path(home) if home is not None else get_fullstack_home()
    today = _utc_today()
    settings = load_settings(path=base / "settings.json")
    caps = dict(settings.get("daily_quota_soft_caps", {}))
    ledger = _load_quota_ledger(base / "quota_ledger.json", today)
    counts = ledger["counts"]

    remaining: dict[str, int] = {}
    exceeded: list[str] = []
    for provider, cap in caps.items():
        used = int(counts.get(provider, 0))
        cap_int = int(cap)
        remaining[provider] = max(0, cap_int - used)
        if used >= cap_int:
            exceeded.append(provider)

    return {
        "date": today,
        "counts": counts,
        "soft_caps": caps,
        "remaining": remaining,
        "exceeded": exceeded,
        "last_events": ledger["last_events"],
    }


def append_telemetry(event: dict[str, Any], *, home: Path | None = None) -> Path:
    """Append a single JSONL telemetry record to telemetry.jsonl."""
    if not isinstance(event, dict):
        raise ValueError("telemetry event must be a dictionary")

    base = Path(home) if home is not None else get_fullstack_home()
    base.mkdir(parents=True, exist_ok=True)
    telemetry_path = base / "telemetry.jsonl"

    record = dict(event)
    record.setdefault("ts", _utc_now_iso())
    line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"

    with telemetry_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)

    return telemetry_path
