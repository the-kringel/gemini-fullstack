"""Antigravity PreToolUse hook: secret-and-hygiene-guard.

Blocks accidental secret leaks when writing/editing hub, handoff, offload,
snapshot, runcard, or .ecosystem.json files (or if invoked on fullstack CLI
commands). Always returns an explicit ``{"decision": "allow"}`` for clean
tool calls because Antigravity requires ``decision`` on PreToolUse responses
(an empty ``{}`` defaults to deny).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

if __package__:
    from . import common
else:
    _HOOKS_DIR = Path(__file__).resolve().parent
    if str(_HOOKS_DIR) not in sys.path:
        sys.path.insert(0, str(_HOOKS_DIR))
    import common  # type: ignore[no-redef]

_PROTECTED_DIR_PARTS = frozenset({"handoffs", "offloads", "agy-handoff"})
_PROTECTED_SUFFIXES = ("snapshot.md", "runcard.json")
_PROTECTED_EXACT_NAMES = frozenset({".ecosystem.json"})

_FULLSTACK_SENSITIVE_CMD_RE = re.compile(
    r"(?is)\bfullstack(?:\.py)?\b.*?\b(?:push-snapshot|log-run|offload)\b"
)


def _is_protected_path(raw_path: str) -> bool:
    if not raw_path or not raw_path.strip():
        return False

    path_obj = Path(raw_path.strip()).expanduser()

    # 1. Inside configured GEMINI_FULLSTACK_HOME (default ~/.gemini/fullstack)
    if common.is_path_within(path_obj, common.get_fullstack_home()):
        return True

    # 2. Explicitly references .gemini/fullstack anywhere in path parts
    lower_parts = [p.lower() for p in path_obj.parts]
    for idx in range(len(lower_parts) - 1):
        if lower_parts[idx] == ".gemini" and lower_parts[idx + 1] == "fullstack":
            return True

    # 3. Inside handoffs/, offloads/, or AGY-Handoff/
    if any(part in _PROTECTED_DIR_PARTS for part in lower_parts):
        return True

    # 4. Target filename looks like snapshot.md, runcard.json, or .ecosystem.json
    basename = path_obj.name.lower()
    if basename in _PROTECTED_EXACT_NAMES:
        return True
    if any(basename.endswith(suffix) for suffix in _PROTECTED_SUFFIXES):
        return True

    return False


def _collect_write_text(tool_name: str, args: dict[str, Any]) -> str:
    chunks: list[str] = []
    if tool_name == "write_file":
        for key in ("Content", "content"):
            val = args.get(key)
            if isinstance(val, str) and val:
                chunks.append(val)
    elif tool_name == "edit_file":
        for key in ("Replacement", "replacement"):
            val = args.get(key)
            if isinstance(val, str) and val:
                chunks.append(val)
        for edits_key in ("Edits", "edits"):
            edits = args.get(edits_key)
            if isinstance(edits, list):
                for item in edits:
                    if isinstance(item, dict):
                        for key in ("Replacement", "replacement"):
                            val = item.get(key)
                            if isinstance(val, str) and val:
                                chunks.append(val)
    return "\n".join(chunks)


def _allow() -> dict[str, Any]:
    return {"decision": "allow"}


def handle(payload: dict[str, Any]) -> dict[str, Any]:
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return _allow()

    tool_name = tool_call.get("name")
    args = tool_call.get("args")
    if not isinstance(tool_name, str) or not isinstance(args, dict):
        return _allow()

    if tool_name in ("write_file", "edit_file"):
        target_path = ""
        for key in ("Path", "path", "TargetFile"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                target_path = val.strip()
                break

        if not _is_protected_path(target_path):
            return _allow()

        text = _collect_write_text(tool_name, args)
        findings = common.detect_secrets(text)
        if findings:
            label_summary = ", ".join(findings[:3])
            return {
                "decision": "deny",
                "reason": (
                    "Blocked by gemini-fullstack secret-and-hygiene-guard: "
                    f"detected possible secret ({label_summary}) in hub/handoff write."
                ),
            }
        return _allow()

    if tool_name == "run_command":
        cmd = ""
        for key in ("CommandLine", "commandLine", "command"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                cmd = val
                break

        if not cmd or not _FULLSTACK_SENSITIVE_CMD_RE.search(cmd):
            return _allow()

        findings = common.detect_secrets(cmd)
        if findings:
            label_summary = ", ".join(findings[:3])
            return {
                "decision": "deny",
                "reason": (
                    "Blocked by gemini-fullstack secret-and-hygiene-guard: "
                    f"detected possible secret ({label_summary}) in fullstack CLI command."
                ),
            }
        return _allow()

    return _allow()


def main() -> None:
    common.run_hook(handle, default_output={"decision": "allow"})


if __name__ == "__main__":
    main()
