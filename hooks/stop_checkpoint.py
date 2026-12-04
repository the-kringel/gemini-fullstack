"""Antigravity Stop hook: closed-loop-checkpoint.

Checks whether notable milestone activity occurred during the session (Colab GPU
jobs, offloads, or new git commits in a registered project). Respects
`stop_hook_mode` from `~/.gemini/fullstack/settings.json`:
  - "advisory" (default): logs advisory telemetry and allows clean stop ({}).
  - "auto": requests one continuation turn to publish a <=16 KiB snapshot and
    sync pending Run Cards, marking `checkpoint_fired` so it never loops.
"""

from __future__ import annotations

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


def _has_new_commits(
    payload: dict[str, Any],
    state: dict[str, Any],
    registry: dict[str, Any],
) -> bool:
    """Fast local .git/HEAD check ONLY if the workspace repo is registered."""
    initial_sha = state.get("initial_git_sha")
    if not isinstance(initial_sha, str) or not initial_sha.strip():
        return False

    paths = common.resolve_workspace_paths(payload)
    state_repo = state.get("project_repo")
    if isinstance(state_repo, str) and state_repo.strip():
        paths.append(Path(state_repo).expanduser())

    registered = common.find_registered_project(paths, registry)
    if registered is None:
        return False

    repo_val = registered.get("repo")
    if not isinstance(repo_val, str) or not repo_val.strip():
        return False

    current_sha = common.read_git_head_sha(Path(repo_val).expanduser())
    if not current_sha:
        return False
    return current_sha.lower() != initial_sha.strip().lower()


def handle(payload: dict[str, Any]) -> dict[str, Any]:
    # Strict termination and loop guards.
    if payload.get("continuationActive"):
        return {}
    if payload.get("terminationReason") != "NO_TOOL_CALL":
        return {}
    if payload.get("fullyIdle") is not True:
        return {}

    home = common.get_fullstack_home()
    conv_id = payload.get("conversationId")
    conv_id_str = conv_id if isinstance(conv_id, str) and conv_id.strip() else "default"

    state = common.load_conversation_state(conv_id_str, home=home)
    if state.get("checkpoint_fired"):
        return {}

    colab_jobs = int(state.get("colab_jobs", 0) or 0)
    offloads = int(state.get("offloads", 0) or 0)

    registry = common.load_registry(home)
    new_commits = _has_new_commits(payload, state, registry)

    if not (colab_jobs > 0 or offloads > 0 or new_commits):
        return {}

    settings = common.load_settings(home)
    mode = str(settings.get("stop_hook_mode", "advisory")).strip().lower() or "advisory"
    now_iso = common.utc_now_iso()

    if mode == "auto":
        state["checkpoint_fired"] = True
        state["checkpoint_ts"] = now_iso
        state["checkpoint_mode"] = "auto"
        common.save_conversation_state(conv_id_str, state, home=home)
        common.append_telemetry(
            {
                "ts": now_iso,
                "event": "stop_checkpoint",
                "conversationId": conv_id_str,
                "mode": "auto",
                "decision": "continue",
                "colab_jobs": colab_jobs,
                "offloads": offloads,
                "new_commits": new_commits,
            },
            home=home,
        )
        return {
            "decision": "continue",
            "reason": (
                "gemini-fullstack (stop_hook_mode=auto): Milestone/GPU activity detected. "
                "Please publish a concise <=16 KiB snapshot via `fullstack.py push-snapshot` "
                "and sync any pending Run Cards before finishing."
            ),
        }

    # Default "advisory" mode: record advisory telemetry and allow clean stop.
    common.append_telemetry(
        {
            "ts": now_iso,
            "event": "stop_checkpoint",
            "conversationId": conv_id_str,
            "mode": mode,
            "decision": "allow_stop",
            "advisory": True,
            "colab_jobs": colab_jobs,
            "offloads": offloads,
            "new_commits": new_commits,
        },
        home=home,
    )
    return {}


def main() -> None:
    common.run_hook(handle)


if __name__ == "__main__":
    main()
