#!/usr/bin/env python3
"""Bootstrap the private GitHub Hub repository for ``gemini-fullstack``.

Pure Python >= 3.10 standard library ONLY.

Uses the authenticated ``gh`` CLI to:
1. Detect the current GitHub username dynamically via ``gh api user --jq .login``
   (zero hardcoded usernames).
2. Verify whether ``<user>/<repo-name>`` (default ``gemini-fullstack-hub``)
   already exists and enforce that it is private.
3. Create the private repository if missing.
4. Initialize ``README.md`` and ``projects/INDEX.md`` if absent.
5. Persist ``hub_repo`` and ``hub_branch`` into ``~/.gemini/fullstack/settings.json``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_HUB_REPO_NAME = "gemini-fullstack-hub"
DEFAULT_HUB_BRANCH = "main"
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

INITIAL_HUB_README = """# Gemini Full-Stack Hub (Private)

Private cross-surface handoff repository linking **Antigravity IDE**, **Gemini Web App**, **Google AI Studio**, and **Google Colab GPU** (`colab-gpu-bridge`).

## Repository Layout

- `projects/INDEX.md` — Master index of registered projects, slugs, Git SHAs, and latest runs.
- `projects/<slug>/snapshot.md` — Concise (`<= 16 KB`) ground-truth project context read by Gemini Web App (`fullstack-planner`).
- `projects/<slug>/runs/*.json` — Compact ML, Colab GPU, Blender, and offload Run Cards (`<= 16 KB` JSON) with links to Google Drive `ML-Hub/` artifacts.
- `projects/<slug>/offloads/<target>/` — Staged, secret-scanned context packets (e.g., for AI Studio Web).
- `projects/<slug>/inbox/*-YYYYMMDD-HHMM.md` — Timestamped architectural plans authored in Gemini Web App and pulled locally into `~/.gemini/fullstack/handoffs/<slug>/`.
- `projects/<slug>/inbox/old/` — Archived consumed plans (never overwritten).

## Guardrails

- **Zero secrets or PII:** Never commit API keys, OAuth tokens, `.env` files, private keys, or credentials.
- **Zero heavy binaries:** Store datasets, checkpoints, `.blend` files, renders, and videos in Google Drive (`ML-Hub/`), never in Git.
"""

INITIAL_PROJECTS_INDEX = """# Gemini Full-Stack Projects Index

| Project | Slug | Tag | Git SHA | Updated | Latest Run |
| --- | --- | --- | --- | --- | --- |
"""


def _get_settings_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_home = os.environ.get("GEMINI_FULLSTACK_HOME", "").strip()
    base = Path(env_home).expanduser() if env_home else (Path.home() / ".gemini" / "fullstack")
    return base / "settings.json"


def _save_hub_settings(
    hub_repo: str,
    hub_branch: str,
    *,
    settings_path: Path | None = None,
) -> Path:
    """Persist ``hub_repo`` and ``hub_branch`` into ``settings.json``."""
    target = _get_settings_path(settings_path)
    try:
        from core.config import update_settings

        update_settings(
            path=target,
            hub_repo=hub_repo,
            hub_branch=hub_branch,
            handoff_mode="1A-github",
        )
        return target
    except Exception:
        # Pure-stdlib atomic fallback if executed standalone without core.config
        data: dict[str, Any] = {
            "version": 1,
            "hub_repo": None,
            "hub_branch": DEFAULT_HUB_BRANCH,
            "handoff_mode": "1A-github",
            "drive_handoff_folder": "AGY-Handoff",
            "drive_ml_hub_folder": "ML-Hub",
            "memory_mode": "markdown",
            "handoffs_dir": None,
            "obsidian_vault": None,
            "stop_hook_mode": "advisory",
            "default_offload_provider": "auto",
            "daily_quota_soft_caps": {"gemini_cli": 900, "aistudio_api": 200},
        }
        if target.is_file():
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data.update(loaded)
        data["hub_repo"] = hub_repo
        data["hub_branch"] = hub_branch
        data["handoff_mode"] = "1A-github"

        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".settings.", suffix=".tmp", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return target


def _run_gh(
    args: list[str],
    *,
    input_text: str | None = None,
    run_fn: Callable[..., Any] = subprocess.run,
) -> subprocess.CompletedProcess[str]:
    return run_fn(
        ["gh", *args],
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _validate_repo_spec(repo_name: str, detected_login: str) -> str:
    cleaned = repo_name.strip().strip("/")
    if not cleaned:
        raise ValueError("Repository name cannot be empty.")
    if "/" in cleaned:
        parts = cleaned.split("/")
        if len(parts) != 2 or not all(_SAFE_SEGMENT_RE.match(p) for p in parts):
            raise ValueError(f"Invalid repository identifier: {repo_name!r}")
        return f"{parts[0]}/{parts[1]}"
    if not _SAFE_SEGMENT_RE.match(cleaned):
        raise ValueError(f"Invalid repository name: {repo_name!r}")
    return f"{detected_login}/{cleaned}"


def _remote_file_exists(
    full_repo: str,
    rel_path: str,
    branch: str,
    *,
    run_fn: Callable[..., Any] = subprocess.run,
) -> bool:
    proc = _run_gh(
        ["api", f"repos/{full_repo}/contents/{rel_path}?ref={branch}"],
        run_fn=run_fn,
    )
    return proc.returncode == 0


def _put_remote_file(
    full_repo: str,
    rel_path: str,
    content: str,
    message: str,
    branch: str,
    *,
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[bool, str]:
    payload = {
        "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    proc = _run_gh(
        [
            "api",
            "--method",
            "PUT",
            f"repos/{full_repo}/contents/{rel_path}",
            "--input",
            "-",
        ],
        input_text=json.dumps(payload),
        run_fn=run_fn,
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "Unknown gh api error").strip()
    return True, ""


def setup_hub_repo(
    *,
    repo_name: str = DEFAULT_HUB_REPO_NAME,
    branch: str = DEFAULT_HUB_BRANCH,
    dry_run: bool = False,
    settings_path: Path | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Ensure the user's private GitHub Hub repo exists, is seeded, and saved in settings."""
    target_settings = _get_settings_path(settings_path)
    result: dict[str, Any] = {
        "status": "dry_run" if dry_run else "ok",
        "dry_run": dry_run,
        "gh_binary": None,
        "github_user": None,
        "hub_repo": None,
        "hub_branch": branch,
        "repo_exists": False,
        "repo_created": False,
        "files_to_initialize": [],
        "files_initialized": [],
        "settings_path": str(target_settings),
        "settings_updated": False,
        "errors": [],
    }

    gh_bin = which_fn("gh")
    result["gh_binary"] = gh_bin
    if not gh_bin:
        result["status"] = "error"
        result["errors"].append(
            "GitHub CLI ('gh') was not found on PATH. Install it via `winget install GitHub.cli` "
            "or https://cli.github.com/ and authenticate with `gh auth login`."
        )
        return result

    user_proc = _run_gh(["api", "user", "--jq", ".login"], run_fn=run_fn)
    login = (user_proc.stdout or "").strip()
    if user_proc.returncode != 0 or not login:
        result["status"] = "error"
        detail = (user_proc.stderr or user_proc.stdout or "").strip()
        result["errors"].append(
            "GitHub CLI is not authenticated. Run `gh auth login` first."
            + (f" ({detail})" if detail else "")
        )
        return result
    result["github_user"] = login

    try:
        full_repo = _validate_repo_spec(repo_name, login)
    except ValueError as exc:
        result["status"] = "error"
        result["errors"].append(str(exc))
        return result
    result["hub_repo"] = full_repo

    view_proc = _run_gh(
        ["repo", "view", full_repo, "--json", "nameWithOwner,isPrivate,defaultBranchRef"],
        run_fn=run_fn,
    )
    if view_proc.returncode == 0:
        result["repo_exists"] = True
        try:
            meta = json.loads(view_proc.stdout or "{}")
        except json.JSONDecodeError:
            meta = {}
        if meta.get("isPrivate") is False:
            result["status"] = "error"
            result["errors"].append(
                f"Repository '{full_repo}' exists and is PUBLIC. Refusing to store private "
                "project handoffs in a public repository. Choose a private repo name via --repo-name."
            )
            return result
        default_branch = (meta.get("defaultBranchRef") or {}).get("name")
        if isinstance(default_branch, str) and default_branch.strip():
            branch = default_branch.strip()
            result["hub_branch"] = branch

    seed_files: list[tuple[str, str, str]] = [
        ("README.md", INITIAL_HUB_README, "chore(hub): initialize README.md"),
        (
            "projects/INDEX.md",
            INITIAL_PROJECTS_INDEX,
            "chore(hub): initialize projects/INDEX.md",
        ),
    ]

    missing_seed_files: list[tuple[str, str, str]] = []
    if result["repo_exists"]:
        for rel_path, content, commit_msg in seed_files:
            if not _remote_file_exists(full_repo, rel_path, branch, run_fn=run_fn):
                missing_seed_files.append((rel_path, content, commit_msg))
    else:
        missing_seed_files = list(seed_files)

    result["files_to_initialize"] = [item[0] for item in missing_seed_files]

    if dry_run:
        return result

    if not result["repo_exists"]:
        create_proc = _run_gh(
            [
                "repo",
                "create",
                full_repo,
                "--private",
                "--description",
                "Private Gemini Full-Stack Handoff Hub",
            ],
            run_fn=run_fn,
        )
        if create_proc.returncode != 0:
            result["status"] = "error"
            detail = (create_proc.stderr or create_proc.stdout or "").strip()
            result["errors"].append(f"Failed to create private repo '{full_repo}': {detail}")
            return result
        result["repo_created"] = True

    for rel_path, content, commit_msg in missing_seed_files:
        ok, err_msg = _put_remote_file(
            full_repo, rel_path, content, commit_msg, branch, run_fn=run_fn
        )
        if not ok:
            result["status"] = "error"
            result["errors"].append(f"Failed to initialize '{rel_path}': {err_msg}")
            return result
        result["files_initialized"].append(rel_path)

    _save_hub_settings(full_repo, branch, settings_path=target_settings)
    result["settings_updated"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create or verify the private GitHub Hub repo and save it in ~/.gemini/fullstack/settings.json."
    )
    parser.add_argument(
        "--repo-name",
        default=DEFAULT_HUB_REPO_NAME,
        help=f"Hub repository name or owner/repo (default: {DEFAULT_HUB_REPO_NAME}).",
    )
    parser.add_argument(
        "--branch",
        default=DEFAULT_HUB_BRANCH,
        help=f"Default branch name (default: {DEFAULT_HUB_BRANCH}).",
    )
    parser.add_argument(
        "--settings-path",
        type=Path,
        default=None,
        help="Optional override path for settings.json (default: ~/.gemini/fullstack/settings.json).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect user and check repo state without creating repositories or editing settings.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    outcome = setup_hub_repo(
        repo_name=args.repo_name,
        branch=args.branch,
        dry_run=args.dry_run,
        settings_path=args.settings_path,
    )

    if args.as_json:
        print(json.dumps(outcome, indent=2))
    else:
        print(f"GitHub Hub Setup [{outcome['status'].upper()}]")
        if outcome["github_user"]:
            print(f"  GitHub User : {outcome['github_user']} (detected via gh CLI)")
        if outcome["hub_repo"]:
            state = "exists (private)" if outcome["repo_exists"] else (
                "would create (--private)" if outcome["dry_run"] else "created (--private)"
            )
            print(f"  Hub Repo    : {outcome['hub_repo']} [{state}]")
            print(f"  Branch      : {outcome['hub_branch']}")
        if outcome["dry_run"]:
            if outcome["files_to_initialize"]:
                print(f"  Would seed  : {', '.join(outcome['files_to_initialize'])}")
            else:
                print("  Seed files  : already present")
            print(f"  Settings    : would update {outcome['settings_path']}")
        else:
            if outcome["files_initialized"]:
                print(f"  Seeded      : {', '.join(outcome['files_initialized'])}")
            if outcome["settings_updated"]:
                print(f"  Settings    : saved hub_repo to {outcome['settings_path']}")
        for err in outcome["errors"]:
            print(f"  ERROR       : {err}")

    return 0 if outcome["status"] in {"ok", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
