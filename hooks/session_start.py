"""Antigravity SessionStart hook: session-context-loader.

Loads local gemini-fullstack state (settings.json, projects.json, .ecosystem.json,
local approved plans, colab-gpu-bridge config, GEMINI_API_KEY, gemini CLI on PATH,
and stop_hook_mode) with zero network calls and emits a compact status summary.
"""

from __future__ import annotations

import os
import shutil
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


def handle(payload: dict[str, Any]) -> dict[str, Any]:
    home = common.get_fullstack_home()
    settings = common.load_settings(home)
    registry = common.load_registry(home)
    paths = common.resolve_workspace_paths(payload)
    project, is_registered = common.resolve_project_context(paths, registry)

    approved_plans = common.count_approved_plans(project, settings, home=home)
    pending_runcards = common.count_pending_runcards(home=home)
    colab_configured = common.is_colab_bridge_configured()
    api_key_set = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    gemini_cli_present = shutil.which("gemini") is not None
    stop_mode = str(settings.get("stop_hook_mode", "advisory")).strip() or "advisory"

    # Record baseline git HEAD for registered projects so Stop hook can detect new commits.
    conv_id = payload.get("conversationId")
    if is_registered and project and isinstance(conv_id, str) and conv_id.strip():
        repo_val = project.get("repo")
        repo_path = Path(repo_val).expanduser() if isinstance(repo_val, str) and repo_val.strip() else None
        if repo_path is None and paths:
            repo_path = paths[0]
        head_sha = common.read_git_head_sha(repo_path) if repo_path is not None else None
        state = common.load_conversation_state(conv_id, home=home)
        state.setdefault("colab_jobs", 0)
        state.setdefault("offloads", 0)
        state["project_slug"] = project.get("slug", "")
        if repo_path is not None:
            state["project_repo"] = str(repo_path)
        if head_sha and not state.get("initial_git_sha"):
            state["initial_git_sha"] = head_sha
        state.setdefault("started_at", common.utc_now_iso())
        common.save_conversation_state(conv_id, state, home=home)

    if project:
        name = str(project.get("project") or project.get("slug") or "unnamed")
        tag = str(project.get("tag") or "-")
        hub = str(project.get("hub_repo") or settings.get("hub_repo") or "unconfigured")
        reg_label = "" if is_registered else " [local .ecosystem.json]"
        line1 = (
            f"[gemini-fullstack] Project: {name}{reg_label} "
            f"(tag={tag}, hub={hub}) | Approved plans: {approved_plans}"
        )
    else:
        cwd_label = paths[0].name if paths else "none"
        line1 = (
            f"[gemini-fullstack] Project: unregistered (cwd={cwd_label}) "
            f"| Approved plans: {approved_plans}"
        )

    if pending_runcards > 0:
        line1 += f" | Pending Run Cards: {pending_runcards}"

    line2 = (
        f"Capabilities: colab-gpu={'configured' if colab_configured else 'unconfigured'} "
        f"| GEMINI_API_KEY={'set' if api_key_set else 'unset'} "
        f"| gemini-cli={'available' if gemini_cli_present else 'missing'} "
        f"| stop_hook_mode={stop_mode}"
    )

    if project:
        line3 = (
            "Workflow: Use `fullstack.py pull` / `push-snapshot` for hub sync, "
            "`colab-gpu-bridge` for heavy GPU/3D jobs, and `fullstack.py offload` for bulk tasks."
        )
    else:
        line3 = (
            "Workflow: Run `fullstack.py register` to link this workspace to a hub "
            "or `fullstack.py doctor` to verify capabilities."
        )

    return common.make_system_message_output(f"{line1}\n{line2}\n{line3}")


def main() -> None:
    common.run_hook(handle)


if __name__ == "__main__":
    main()
