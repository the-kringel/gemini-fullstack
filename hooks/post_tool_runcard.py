"""Antigravity PostToolUse hook: gpu-runcard-capture.

Observes `run_command` executions for `colab_bridge.py`, `fullstack.py offload`,
and `fullstack.py detour`. Appends compact structured telemetry to
`~/.gemini/fullstack/telemetry.jsonl` and updates per-conversation marker state
at `~/.gemini/fullstack/state/<conversationId>.json` without ever overwriting
tool output.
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

_COLAB_BRIDGE_RE = re.compile(
    r"(?i)\bcolab_bridge\.py\b(?:\s+([a-zA-Z0-9_-]+))?"
)
_FULLSTACK_OFFLOAD_RE = re.compile(
    r"(?is)\bfullstack\.py\b.*?\boffload\b"
)
_FULLSTACK_DETOUR_RE = re.compile(
    r"(?is)\bfullstack\.py\b.*?\bdetour\b"
)


def handle(payload: dict[str, Any]) -> dict[str, Any]:
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {}

    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {}

    cmd = ""
    for key in ("CommandLine", "commandLine", "command"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            cmd = val
            break

    if not cmd:
        return {}

    colab_match = _COLAB_BRIDGE_RE.search(cmd)
    offload_match = _FULLSTACK_OFFLOAD_RE.search(cmd)
    detour_match = _FULLSTACK_DETOUR_RE.search(cmd)

    if not (colab_match or offload_match or detour_match):
        return {}

    home = common.get_fullstack_home()
    conv_id = payload.get("conversationId")
    conv_id_str = conv_id if isinstance(conv_id, str) and conv_id.strip() else "default"
    error_val = payload.get("error")
    error_str = error_val if isinstance(error_val, str) else ""
    ok = not bool(error_str.strip())

    state = common.load_conversation_state(conv_id_str, home=home)
    colab_jobs = int(state.get("colab_jobs", 0) or 0)
    offloads = int(state.get("offloads", 0) or 0)

    kinds: list[str] = []
    subcommand = ""
    if colab_match:
        colab_jobs += 1
        kinds.append("colab_job")
        subcommand = (colab_match.group(1) or "").lower()
    if offload_match:
        offloads += 1
        kinds.append("offload")
    if detour_match:
        offloads += 1
        kinds.append("detour")

    now_iso = common.utc_now_iso()
    state["colab_jobs"] = colab_jobs
    state["offloads"] = offloads
    state["last_event_ts"] = now_iso
    state["last_kind"] = kinds[0]
    state["last_ok"] = ok
    common.save_conversation_state(conv_id_str, state, home=home)

    event: dict[str, Any] = {
        "ts": now_iso,
        "event": "post_tool_runcard",
        "conversationId": conv_id_str,
        "kind": kinds[0] if len(kinds) == 1 else ",".join(kinds),
        "ok": ok,
        "error": error_str[:200] if error_str else "",
    }
    if subcommand:
        event["subcommand"] = subcommand
    common.append_telemetry(event, home=home)

    return {}


def main() -> None:
    common.run_hook(handle)


if __name__ == "__main__":
    main()
