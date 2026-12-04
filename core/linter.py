"""Content linting, secret scanning, frontmatter helpers, and safe archiving."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

MAX_PLAN_BYTES = 204_800
MAX_SNAPSHOT_BYTES = 16_384
MAX_RUN_CARD_BYTES = 16_384

_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")
_TAG_RE = re.compile(r"^#?[A-Za-z0-9](?:[A-Za-z0-9/_-]{0,62}[A-Za-z0-9])?$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI-style key (sk-...)", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("HuggingFace token (hf_...)", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    (
        "GitHub token (ghp_/gho_/github_pat_...)",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"),
    ),
    ("AWS Access Key ID (AKIA...)", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key (AIza...)", re.compile(r"\bAIza[0-9A-Za-z_-]{25,}")),
    ("Google OAuth client secret (GOCSPX-...)", re.compile(r"\bGOCSPX-[A-Za-z0-9_-]{16,}")),
    (
        "PEM private key header",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "Bearer authorization token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"),
    ),
)

_ENV_ASSIGNMENT_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_]*(?:_API_KEY|_SECRET|_TOKEN|_PASSWORD)|API_KEY|SECRET_KEY|ACCESS_TOKEN|PASSWORD)\s*=\s*(['\"]?)([^\s'\"#<>`]{8,})\2",
    re.IGNORECASE,
)

_ENV_VALUE_ALLOWLIST = frozenset(
    {
        "true",
        "false",
        "none",
        "null",
        "undefined",
        "redacted",
        "placeholder",
        "changeme",
        "change_me",
        "your_api_key",
        "your_key_here",
        "your_token_here",
        "your_secret_here",
    }
)

_STRICT_MODEL_WORDS_RE = re.compile(
    r"\b(?:claude|chatgpt|openai|gpt-?3(?:\.5)?|gpt-?4[o\w-]*|gpt-?5[\w-]*|gemini|anthropic|copilot|deepseek|llama-?\d)\b",
    re.IGNORECASE,
)


class LintError(ValueError):
    """Raised when content, identifiers, or paths fail safety/hygiene checks."""


def scan_secrets(text: str) -> list[str]:
    """Scan text for leaked credentials and return descriptive finding labels.

    Never includes the matched secret value in returned findings.
    """
    if not text:
        return []

    findings: list[str] = []
    seen: set[str] = set()

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text) and label not in seen:
            findings.append(label)
            seen.add(label)

    for match in _ENV_ASSIGNMENT_RE.finditer(text):
        var_name = match.group(1)
        raw_value = match.group(3).strip()
        if not raw_value:
            continue
        if raw_value.startswith(("$", "{", "<", "%")):
            continue
        lowered = raw_value.lower().strip(".,;:")
        if lowered in _ENV_VALUE_ALLOWLIST or set(lowered) <= {"x", "*", "."}:
            continue
        label = f"Inline secret assignment ({var_name}=...)"
        if label not in seen:
            findings.append(label)
            seen.add(label)

    return findings


def validate_slug(slug: str, field_name: str = "slug") -> str:
    """Validate that a slug is safe for filenames, URLs, and registry keys."""
    if not isinstance(slug, str) or not slug:
        raise LintError(f"{field_name} must be a non-empty string")
    if "/" in slug or "\\" in slug or ".." in slug:
        raise LintError(f"{field_name} contains disallowed path characters: {slug!r}")
    if not _SLUG_RE.match(slug):
        raise LintError(
            f"{field_name} must match lowercase alphanumeric/hyphen/underscore pattern: {slug!r}"
        )
    if slug.lower() in _WINDOWS_RESERVED_NAMES:
        raise LintError(f"{field_name} uses a Windows reserved name: {slug!r}")
    return slug


def validate_tag(tag: str | None) -> str | None:
    """Validate an optional project tag (e.g., '#my-project' or 'my-project')."""
    if tag is None:
        return None
    if not isinstance(tag, str):
        raise LintError("tag must be a string or None")
    cleaned = tag.strip()
    if not cleaned:
        return None
    if ".." in cleaned or "//" in cleaned or "\\" in cleaned or any(ch.isspace() for ch in cleaned):
        raise LintError(f"Invalid tag format: {tag!r}")
    if not _TAG_RE.match(cleaned):
        raise LintError(f"Invalid tag characters: {tag!r}")
    return cleaned


def validate_plan_content(content: str, *, strict_model_words: bool = False) -> None:
    """Validate a handoff plan or offload packet for size, secrets, and optional model words."""
    if not isinstance(content, str) or not content.strip():
        raise LintError("Plan content must be a non-empty string")

    byte_size = len(content.encode("utf-8"))
    if byte_size > MAX_PLAN_BYTES:
        raise LintError(
            f"Plan content exceeds maximum size ({byte_size} > {MAX_PLAN_BYTES} bytes)"
        )

    findings = scan_secrets(content)
    if findings:
        raise LintError(f"Secret(s) detected in plan content: {', '.join(findings)}")

    if strict_model_words:
        matches = sorted({m.group(0) for m in _STRICT_MODEL_WORDS_RE.finditer(content)})
        if matches:
            raise LintError(
                f"Disallowed AI model words found in strict mode: {', '.join(matches)}"
            )


def validate_snapshot_content(content: str) -> None:
    """Validate a project snapshot for size (<= 16 KiB) and absence of secrets."""
    if not isinstance(content, str) or not content.strip():
        raise LintError("Snapshot content must be a non-empty string")

    byte_size = len(content.encode("utf-8"))
    if byte_size > MAX_SNAPSHOT_BYTES:
        raise LintError(
            f"Snapshot content exceeds maximum size ({byte_size} > {MAX_SNAPSHOT_BYTES} bytes)"
        )

    findings = scan_secrets(content)
    if findings:
        raise LintError(f"Secret(s) detected in snapshot content: {', '.join(findings)}")


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        inner = value[1:-1]
        if value[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    return value


def _format_yaml_value(value: str) -> str:
    clean = " ".join(str(value).splitlines()).strip()
    if not clean:
        return '""'
    needs_quotes = (
        any(ch in clean for ch in (":", "#", "{", "}", "[", "]", '"', "'", "\t"))
        or clean[0] in ("-", "?", "*", "&", "!", "|", ">", "%", "@", "`")
        or clean.lower() in {"true", "false", "null", "none", "yes", "no"}
    )
    if needs_quotes:
        escaped = clean.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return clean


def parse_frontmatter(content: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter delimited by '---' lines.

    Returns (metadata_dict, body_text). If no valid frontmatter block exists,
    returns ({}, original_content).
    """
    if not content:
        return {}, ""

    text = content.lstrip("\ufeff")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, content

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, content

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        clean_key = key.strip()
        if not clean_key:
            continue
        meta[clean_key] = _strip_quotes(raw_val)

    body_lines = lines[end_idx + 1 :]
    if body_lines and body_lines[0] == "":
        body_lines = body_lines[1:]
    body = "\n".join(body_lines)
    return meta, body


def ensure_frontmatter(content: str, fields: dict[str, str]) -> str:
    """Ensure frontmatter contains all provided key/value pairs, preserving others."""
    existing, body = parse_frontmatter(content)
    merged = dict(existing)
    for key, value in fields.items():
        if value is not None:
            merged[str(key).strip()] = str(value)

    fm_lines = ["---"]
    for key, value in merged.items():
        fm_lines.append(f"{key}: {_format_yaml_value(value)}")
    fm_lines.append("---")

    body_normalized = body.replace("\r\n", "\n").replace("\r", "\n").lstrip("\n")
    if body_normalized:
        return "\n".join(fm_lines) + "\n\n" + body_normalized
    return "\n".join(fm_lines) + "\n"


def format_timestamp_suffix(dt: datetime | None = None) -> str:
    """Format a UTC timestamp suffix as '-YYYYMMDD-HHMM'."""
    if dt is None:
        current = datetime.now(timezone.utc)
    elif dt.tzinfo is not None:
        current = dt.astimezone(timezone.utc)
    else:
        current = dt
    return current.strftime("-%Y%m%d-%H%M")


def safe_archive_path(target_dir: Path, filename: str) -> Path:
    """Return a non-colliding path under '<target_dir>/old/<filename>'.

    On collision, appends ' (YYYYMMDD-HHMMSS)' (and an incrementing counter if
    needed within the same second) before the extension, guaranteeing zero
    overwrites or deletions.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise LintError("filename must be a non-empty string")
    if "/" in filename or "\\" in filename or filename in {".", ".."} or ".." in filename:
        raise LintError(f"Unsafe archive filename: {filename!r}")

    archive_dir = Path(target_dir) / "old"
    candidate = archive_dir / filename
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    stamped = archive_dir / f"{stem} ({stamp}){suffix}"
    if not stamped.exists():
        return stamped

    counter = 2
    while True:
        numbered = archive_dir / f"{stem} ({stamp}-{counter}){suffix}"
        if not numbered.exists():
            return numbered
        counter += 1
