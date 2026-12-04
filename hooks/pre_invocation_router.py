"""Antigravity PreInvocation hook: quota-and-gpu-router.

Fires ONLY on invocationNum == 1 so mid-turn tool loops are never spammed.
Detects GPU/ML/3D, Notebook research, AI Studio offload, and hub plan-sync
intent from lastUserInput and injects concise routing hints.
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

_ROUTES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "gpu",
        re.compile(
            r"(?i)(?:"
            r"\bblender\b|\bcycles\b|\b3d\s+render(?:ing|s)?\b|"
            r"\bfine[\s-]?tun(?:e|ing|ed)\b|\blora\b|\bpytorch\b|"
            r"\btrain(?:\s+a|\s+the)?\s+model\b|\bcuda\b|\bdiffusion\b|"
            r"\btriposr\b|\bhunyuan\b|\bcolab\s+gpu\b|\bgpu\s+job\b"
            r")"
        ),
        "GPU/ML/3D detected -> use `colab-gpu-bridge` (`colab_bridge.py blender|ml|python`) "
        "for heavy compute and emit a Run Card (`--log-to-hub`).",
    ),
    (
        "notebook",
        re.compile(
            r"(?i)(?:"
            r"\bnotebooklm\b|\bgemini\s+notebook(?:s)?\b|\baudio\s+overview(?:s)?\b|"
            r"\bresearch\s+detour\b|\bsend\s+to\s+notebook\b|\bliterature\s+review\b"
            r")"
        ),
        "Notebook synthesis detected -> use the `notebook-research` skill / "
        "`fullstack.py detour` to stage grounded source packets.",
    ),
    (
        "offload",
        re.compile(
            r"(?i)(?:"
            r"\bai\s+studio\b|\boffload(?:ing|ed)?\b|\btranscrib(?:e|ing|ed)\b|"
            r"\byoutube\b|\banalyz(?:e|ing)\s+(?:a\s+|the\s+|this\s+)?pdf(?:s)?\b|"
            r"\bbulk\s+summariz(?:e|ing|ation)\b|\bgemini[\s-]cli\b|\bsecond\s+opinion\b"
            r")"
        ),
        "Bulk/multimodal offload detected -> use the `ai-studio-offload` skill / "
        "`fullstack.py offload` (respecting AI Studio Web / AI Pro, `gemini-cli`, and optional API tiers).",
    ),
    (
        "hub_sync",
        re.compile(
            r"(?i)(?:"
            r"\bpull\s+(?:the\s+|a\s+|my\s+)?plan(?:s)?\b|\bhandoff[\s-]?sync\b|"
            r"\bfrom\s+gemini\s+web\b|\bsync\s+(?:the\s+)?hub\b|\bpush[\s-]?snapshot\b"
            r")"
        ),
        "Hub plan/snapshot sync detected -> use the `hub-sync` skill / "
        "`fullstack.py pull` or `fullstack.py push-snapshot`.",
    ),
)


def handle(payload: dict[str, Any]) -> dict[str, Any]:
    inv_num = payload.get("invocationNum")
    if isinstance(inv_num, bool) or inv_num != 1:
        return {}

    user_input = payload.get("lastUserInput")
    if not isinstance(user_input, str) or not user_input.strip():
        return {}

    hints: list[str] = []
    for _key, pattern, hint in _ROUTES:
        if pattern.search(user_input):
            hints.append(hint)

    if not hints:
        return {}

    if len(hints) == 1:
        message = f"[gemini-fullstack router] {hints[0]}"
    else:
        body = "\n".join(f"- {h}" for h in hints)
        message = f"[gemini-fullstack router]\n{body}"

    return common.make_system_message_output(message)


def main() -> None:
    common.run_hook(handle)


if __name__ == "__main__":
    main()
