"""Shared pure-stdlib utilities for gemini-fullstack Antigravity lifecycle hooks.

This module is intentionally self-contained (zero dependency on ``core/`` or
third-party packages) so every hook script starts quickly (<150ms), makes zero
network calls, and fails open on any unexpected I/O or JSON error.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PLUGIN_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SETTINGS: dict[str, Any] = {
    "version": 1,
    "hub_repo": "",
    "hub_branch": "main",
    "handoff_mode": "github",
    "handoffs_dir": "",
    "stop_hook_mode": "advisory",
    "default_offload_provider": "auto",
}

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")

# Ordered secret detectors: (label, compiled regex)
_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PEM private key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("Google API key (AIza...)", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    (
        "Google OAuth client secret (GOCSPX-...)",
        re.compile(r"\bGOCSPX-[0-9A-Za-z_-]{16,}"),
    ),
    (
        "GitHub fine-grained PAT (github_pat_...)",
        re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}"),
    ),
    (
        "GitHub personal access token (ghp_...)",
        re.compile(r"\bghp_[0-9A-Za-z]{20,}"),
    ),
    ("GitHub OAuth token (gho_...)", re.compile(r"\bgho_[0-9A-Za-z]{20,}")),
    (
        "Secret API key (sk-...)",
        re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[0-9A-Za-z_-]{20,}"),
    ),
    ("Hugging Face token (hf_...)", re.compile(r"\bhf_[0-9A-Za-z]{20,}")),
    ("AWS access key ID (AKIA...)", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)

_INLINE_ASSIGN_RE = re.compile(
    r"(?i)(?:^|[\s\"'`,;{(])"
    r"([A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD))"
    r"\s*=\s*"
    r"[\"']?([^\s\"'`,;})]{6,})[\"']?"
)

_PLACEHOLDER_PREFIXES = ("$", "{", "<", "[", "(", "%")
_PLACEHOLDER_EXACT = frozenset(
    {
        "redacted",
        "placeholder",
        "changeme",
        "change_me",
        "change-me",
        "example",
        "dummy",
        "sample",
        "replace_me",
        "replace-me",
        "none",
        "null",
        "empty",
        "unset",
        "undefined",
        "todo",
        "true",
        "false",
    }
)
_PLACEHOLDER_SUBSTRINGS = (
    "your_api_key",
    "your-api-key",
    "your_secret",
    "your-secret",
    "your_password",
    "your-password",
    "your_token",
    "your-token",
    "example_",
    "example-",
    "placeholder",
    "redacted",
    "***",
    "...",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 compact format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_fullstack_home() -> Path:
    """Resolve persistent gemini-fullstack state directory."""
    override = os.environ.get("GEMINI_FULLSTACK_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gemini" / "fullstack"


def get_colab_config_path() -> Path:
    """Resolve path to colab_gpu_bridge.json."""
    override = os.environ.get("COLAB_GPU_BRIDGE_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".gemini" / "colab_gpu_bridge.json"


def is_colab_bridge_configured() -> bool:
    """Check local disk for a valid non-empty colab_gpu_bridge.json."""
    cfg_path = get_colab_config_path()
    try:
        if not cfg_path.is_file():
            return False
        data = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
        return isinstance(data, dict) and len(data) > 0
    except Exception:
        return False


def read_stdin_payload() -> dict[str, Any]:
    """Read and parse the JSON payload sent on stdin."""
    raw = ""
    try:
        if hasattr(sys.stdin, "buffer") and sys.stdin.buffer is not None:
            raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        else:
            raw = sys.stdin.read()
    except Exception:
        return {}
    raw = raw.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def emit_json(payload: dict[str, Any]) -> None:
    """Write a compact JSON object to stdout."""
    text = json.dumps(payload, ensure_ascii=True)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def run_hook(
    handler: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    default_output: dict[str, Any] | None = None,
) -> None:
    """Execute a hook handler with strict fail-open guarantees."""
    fallback = dict(default_output) if isinstance(default_output, dict) else {}
    try:
        payload = read_stdin_payload()
        result = handler(payload)
        if not isinstance(result, dict):
            result = dict(fallback)
    except Exception:
        result = dict(fallback)
    try:
        emit_json(result)
    except Exception:
        try:
            sys.stdout.write(json.dumps(fallback, ensure_ascii=True) + "\n")
            sys.stdout.flush()
        except Exception:
            pass


def make_system_message_output(text: str) -> dict[str, Any]:
    """Build an Antigravity injectSteps systemMessage payload (camelCase)."""
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": text,
                }
            }
        ]
    }


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def load_settings(home: Path | None = None) -> dict[str, Any]:
    """Load ~/.gemini/fullstack/settings.json merged onto defaults."""
    base = dict(DEFAULT_SETTINGS)
    fs_home = home or get_fullstack_home()
    raw = _read_json_dict(fs_home / "settings.json")
    if raw:
        base.update(raw)
    return base


def load_registry(home: Path | None = None) -> dict[str, Any]:
    """Load ~/.gemini/fullstack/projects.json safely."""
    fs_home = home or get_fullstack_home()
    raw = _read_json_dict(fs_home / "projects.json")
    if raw and isinstance(raw.get("projects"), dict):
        return raw
    return {"version": 1, "projects": {}}


def sanitize_conversation_id(conversation_id: str | None) -> str:
    """Normalize conversationId into a safe single-segment filename stem."""
    if not conversation_id or not isinstance(conversation_id, str):
        return "default"
    cleaned = _SAFE_ID_RE.sub("_", conversation_id.strip()).strip("._")
    if not cleaned:
        return "default"
    return cleaned[:96]


def get_conversation_state_path(
    conversation_id: str | None, home: Path | None = None
) -> Path:
    """Return path to ~/.gemini/fullstack/state/<conversationId>.json."""
    fs_home = home or get_fullstack_home()
    safe_id = sanitize_conversation_id(conversation_id)
    return fs_home / "state" / f"{safe_id}.json"


def load_conversation_state(
    conversation_id: str | None, home: Path | None = None
) -> dict[str, Any]:
    """Load per-conversation marker state dict, returning {} if absent."""
    path = get_conversation_state_path(conversation_id, home=home)
    data = _read_json_dict(path)
    return data if data is not None else {}


def save_conversation_state(
    conversation_id: str | None,
    state: dict[str, Any],
    home: Path | None = None,
) -> None:
    """Persist per-conversation marker state safely (fail-open)."""
    try:
        path = get_conversation_state_path(conversation_id, home=home)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(state, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def append_telemetry(event: dict[str, Any], home: Path | None = None) -> None:
    """Append one compact JSONL event to ~/.gemini/fullstack/telemetry.jsonl."""
    try:
        fs_home = home or get_fullstack_home()
        fs_home.mkdir(parents=True, exist_ok=True)
        record = dict(event)
        record.setdefault("ts", utc_now_iso())
        line = json.dumps(record, ensure_ascii=True, separators=(",", ":"))
        with (fs_home / "telemetry.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def normalize_path_key(path: str | Path) -> str:
    """Normalize a filesystem path for cross-platform prefix comparison."""
    try:
        resolved = Path(path).expanduser().resolve(strict=False)
        text = str(resolved)
    except Exception:
        text = str(path)
    return os.path.normcase(os.path.normpath(text))


def is_path_within(candidate: str | Path, root: str | Path) -> bool:
    """Return True if candidate equals or is nested inside root."""
    cand_key = normalize_path_key(candidate)
    root_key = normalize_path_key(root)
    if not cand_key or not root_key:
        return False
    if cand_key == root_key:
        return True
    sep = os.sep
    if not root_key.endswith(sep):
        root_key += sep
    return cand_key.startswith(root_key)


def resolve_workspace_paths(payload: dict[str, Any]) -> list[Path]:
    """Collect deduplicated candidate paths from cwd and workspacePaths."""
    raw_paths: list[str] = []
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        raw_paths.append(cwd.strip())
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for item in ws_paths:
            if isinstance(item, str) and item.strip():
                raw_paths.append(item.strip())

    seen: set[str] = set()
    result: list[Path] = []
    for raw in raw_paths:
        key = normalize_path_key(raw)
        if key and key not in seen:
            seen.add(key)
            result.append(Path(raw).expanduser())
    return result


def load_ecosystem_file(directory: Path) -> dict[str, Any] | None:
    """Load <directory>/.ecosystem.json if present and valid."""
    return _read_json_dict(directory / ".ecosystem.json")


def find_registered_project(
    paths: list[Path], registry: dict[str, Any]
) -> dict[str, Any] | None:
    """Find the most specific project in projects.json matching any candidate path."""
    projects = registry.get("projects")
    if not isinstance(projects, dict):
        return None

    best_match: dict[str, Any] | None = None
    best_len = -1

    for candidate in paths:
        for slug, entry in projects.items():
            if not isinstance(entry, dict):
                continue
            repo_val = entry.get("repo")
            if not isinstance(repo_val, str) or not repo_val.strip():
                continue
            if is_path_within(candidate, repo_val):
                repo_len = len(normalize_path_key(repo_val))
                if repo_len > best_len:
                    merged = dict(entry)
                    merged.setdefault("slug", slug)
                    best_match = merged
                    best_len = repo_len
    return best_match


def resolve_project_context(
    paths: list[Path], registry: dict[str, Any]
) -> tuple[dict[str, Any] | None, bool]:
    """Resolve project metadata from projects.json and/or <cwd>/.ecosystem.json.

    Returns ``(project_dict_or_None, is_registered_in_projects_json)``.
    """
    registered = find_registered_project(paths, registry)

    eco_data: dict[str, Any] | None = None
    eco_dir: Path | None = None
    for candidate in paths:
        loaded = load_ecosystem_file(candidate)
        if loaded:
            eco_data = loaded
            eco_dir = candidate
            break

    if registered is not None:
        combined = dict(registered)
        if eco_data:
            # Fill any missing fields from .ecosystem.json without clobbering registry
            for key, val in eco_data.items():
                if val and not combined.get(key):
                    combined[key] = val
        return combined, True

    if eco_data:
        slug = eco_data.get("slug")
        projects = registry.get("projects")
        if isinstance(slug, str) and isinstance(projects, dict) and slug in projects:
            reg_entry = projects[slug]
            if isinstance(reg_entry, dict):
                combined = dict(reg_entry)
                combined.setdefault("slug", slug)
                for key, val in eco_data.items():
                    if val and not combined.get(key):
                        combined[key] = val
                return combined, True

        fallback = dict(eco_data)
        if eco_dir is not None:
            fallback.setdefault("repo", str(eco_dir))
        return fallback, False

    return None, False


def parse_frontmatter_status(md_path: Path) -> str | None:
    """Fast local read of YAML frontmatter `status:` field in a markdown plan."""
    try:
        with md_path.open("rb") as fh:
            head = fh.read(4096).decode("utf-8", errors="replace")
    except Exception:
        return None

    lines = head.splitlines()
    if not lines or lines[0].strip() != "---":
        return None

    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if ":" not in stripped:
            continue
        key, _, val = stripped.partition(":")
        if key.strip().lower() == "status":
            cleaned = val.strip().strip("\"'").strip().lower()
            return cleaned or None
    return None


def count_approved_plans(
    project: dict[str, Any] | None,
    settings: dict[str, Any],
    home: Path | None = None,
) -> int:
    """Count local markdown plans with frontmatter `status: approved`."""
    fs_home = home or get_fullstack_home()
    candidate_dirs: list[Path] = []

    if project:
        hdir = project.get("handoff_dir")
        if isinstance(hdir, str) and hdir.strip():
            candidate_dirs.append(Path(hdir).expanduser())
        slug = project.get("slug")
        if isinstance(slug, str) and slug.strip():
            settings_hdir = settings.get("handoffs_dir")
            if isinstance(settings_hdir, str) and settings_hdir.strip():
                candidate_dirs.append(Path(settings_hdir).expanduser() / slug)
            candidate_dirs.append(fs_home / "handoffs" / slug)
    else:
        root_handoffs = fs_home / "handoffs"
        if root_handoffs.is_dir():
            try:
                for child in root_handoffs.iterdir():
                    if child.is_dir() and child.name.lower() not in ("old", "archive"):
                        candidate_dirs.append(child)
            except Exception:
                pass

    seen_files: set[str] = set()
    approved = 0
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        try:
            for item in directory.iterdir():
                if not item.is_file() or item.suffix.lower() != ".md":
                    continue
                key = normalize_path_key(item)
                if key in seen_files:
                    continue
                seen_files.add(key)
                if parse_frontmatter_status(item) == "approved":
                    approved += 1
        except Exception:
            continue
    return approved


def count_pending_runcards(home: Path | None = None) -> int:
    """Count JSON run cards waiting in ~/.gemini/fullstack/pending_runcards/."""
    fs_home = home or get_fullstack_home()
    pending_dir = fs_home / "pending_runcards"
    if not pending_dir.is_dir():
        return 0
    try:
        return sum(
            1
            for item in pending_dir.iterdir()
            if item.is_file() and item.suffix.lower() == ".json"
        )
    except Exception:
        return 0


def read_git_head_sha(repo_path: Path) -> str | None:
    """Read current git HEAD commit SHA from .git directly (no subprocess)."""
    try:
        cur = repo_path.expanduser().resolve(strict=False)
        git_dir: Path | None = None
        for _ in range(8):
            candidate = cur / ".git"
            if candidate.is_dir():
                git_dir = candidate
                break
            if candidate.is_file():
                content = candidate.read_text(encoding="utf-8", errors="replace").strip()
                if content.lower().startswith("gitdir:"):
                    raw_target = content.split(":", 1)[1].strip()
                    target = Path(raw_target)
                    if not target.is_absolute():
                        target = (cur / target).resolve(strict=False)
                    if target.is_dir():
                        git_dir = target
                        break
            if cur.parent == cur:
                break
            cur = cur.parent

        if git_dir is None:
            return None

        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return None

        head_text = head_file.read_text(encoding="utf-8", errors="replace").strip()
        if head_text.startswith("ref:"):
            ref_name = head_text.split(":", 1)[1].strip()
            ref_file = git_dir / Path(*ref_name.split("/"))
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                if _HEX_SHA_RE.match(sha):
                    return sha.lower()

            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_name:
                        if _HEX_SHA_RE.match(parts[0]):
                            return parts[0].lower()
            return None

        if _HEX_SHA_RE.match(head_text):
            return head_text.lower()
        return None
    except Exception:
        return None


def _is_placeholder_secret(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return True
    if stripped[0] in _PLACEHOLDER_PREFIXES:
        return True
    lower = stripped.lower()
    if lower in _PLACEHOLDER_EXACT:
        return True
    if any(sub in lower for sub in _PLACEHOLDER_SUBSTRINGS):
        return True
    if len(set(lower)) == 1:
        # e.g. "xxxxxxxx" or "00000000"
        return True
    return False


def detect_secrets(text: str) -> list[str]:
    """Scan text for leaked secret tokens or inline credential assignments.

    Returns a deduplicated list of human-readable pattern labels (never returns
    the raw secret values themselves).
    """
    if not text:
        return []

    findings: list[str] = []
    seen: set[str] = set()

    for label, pattern in _TOKEN_PATTERNS:
        if pattern.search(text) and label not in seen:
            seen.add(label)
            findings.append(label)

    for match in _INLINE_ASSIGN_RE.finditer(text):
        key_name = match.group(1)
        value = match.group(2)
        if _is_placeholder_secret(value):
            continue
        label = f"inline credential assignment ({key_name}=...)"
        if label not in seen:
            seen.add(label)
            findings.append(label)

    return findings
