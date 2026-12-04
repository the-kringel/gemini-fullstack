"""Unified CLI for gemini-fullstack (pure Python >=3.10 stdlib only).

Entrypoint: ``fullstack.py`` at repository root calls ``core.cli.main()``.

Subcommands:
    doctor, config, init, register, status, pull, push-snapshot,
    log-run, offload, detour, hygiene, enable-mcp
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from core.config import (
    append_telemetry,
    find_project_for_path,
    get_fullstack_home,
    get_quota_summary,
    load_registry,
    load_settings,
    record_quota_event,
    register_project,
    slugify,
    update_settings,
)
from core.drive_bridge import prepare_notebook_source_packet
from core.github_hub import GitHubHubClient
from core.hygiene import run_hygiene
from core.linter import LintError, scan_secrets, validate_snapshot_content
from core.offloader import detect_available_pools, offload_task
from core.run_cards import (
    VALID_KINDS,
    RunCardError,
    build_run_card,
    validate_run_card,
    write_run_card_local,
)
from mcp_proxies.setup_adc_venv import setup_adc_mcp


def _add_json_flag(parser: argparse.ArgumentParser, *, is_root: bool = False) -> None:
    if is_root:
        parser.add_argument(
            "--json",
            action="store_true",
            default=False,
            dest="as_json",
            help="Emit machine-readable JSON output.",
        )
    else:
        parser.add_argument(
            "--json",
            action="store_true",
            default=argparse.SUPPRESS,
            dest="as_json_sub",
            help="Emit machine-readable JSON output.",
        )


def _is_json_mode(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "as_json", False) or getattr(args, "as_json_sub", False))


def _emit(payload: dict[str, Any], *, as_json: bool, pretty_lines: list[str] | None = None) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    if pretty_lines is not None:
        print("\n".join(pretty_lines))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _detect_git_sha(cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _parse_metric_pairs(pairs: Sequence[str] | None) -> dict[str, int | float]:
    metrics: dict[str, int | float] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --metric {raw!r}; expected key=value.")
        key, val_str = raw.split("=", 1)
        key = key.strip()
        val_str = val_str.strip()
        if not key:
            raise ValueError(f"Metric key cannot be empty in {raw!r}.")
        try:
            if any(ch in val_str for ch in (".", "e", "E")):
                parsed: int | float = float(val_str)
            else:
                parsed = int(val_str)
        except ValueError as exc:
            raise ValueError(
                f"Metric {key!r} value {val_str!r} must be a finite int or float."
            ) from exc
        if not math.isfinite(parsed):
            raise ValueError(f"Metric {key!r} must be finite.")
        metrics[key] = parsed
    return metrics


def _read_recent_telemetry(home: Path, limit: int = 5) -> list[dict[str, Any]]:
    telemetry_path = home / "telemetry.jsonl"
    if not telemetry_path.is_file() or limit <= 0:
        return []
    try:
        lines = telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                out.append(parsed)
        except json.JSONDecodeError:
            continue
    return out


def _resolve_hub_repo(
    explicit: str | None,
    project_entry: Mapping[str, Any] | None,
    settings: Mapping[str, Any],
) -> str | None:
    for candidate in (
        explicit,
        project_entry.get("hub_repo") if project_entry else None,
        settings.get("hub_repo"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def _build_doctor_next_steps(
    pools: Mapping[str, Mapping[str, Any]],
    settings: Mapping[str, Any],
) -> dict[str, list[str]]:
    tier0: list[str] = []
    tier1: list[str] = []
    tier2: list[str] = []

    gh = pools.get("github_hub", {})
    if not gh.get("authenticated"):
        tier0.append(
            "Authenticate GitHub CLI (`gh auth login`) or set `GITHUB_TOKEN` to enable GitHub Hub sync."
        )
    if not gh.get("hub_repo"):
        tier0.append(
            "Configure your private GitHub Hub repo: `python fullstack.py config --hub-repo <owner>/<repo>`."
        )
    gd = pools.get("gdrive_gdocs", {})
    if not gd.get("ready"):
        tier0.append(
            "Install/enable the `gdrive` and `gdocs` Antigravity plugins for Drive/Docs handoff."
        )
    if not tier0:
        tier0.append("Tier 0 (Spine + AI Studio Web + Drive/Docs) is ready.")

    if not pools.get("gemini_cli", {}).get("ready"):
        tier1.append(
            "Install `@google/gemini-cli` (`npm i -g @google/gemini-cli`) for autonomous Google-account text/code offload."
        )
    if not pools.get("aistudio_api", {}).get("ready"):
        tier1.append(
            "Optionally set `GEMINI_API_KEY` (or install `gemini-api`) to enable direct AI Studio API offload."
        )
    if not pools.get("colab_gpu", {}).get("ready"):
        tier1.append(
            "Configure `colab-gpu-bridge` (`~/.gemini/colab_gpu_bridge.json`) for headless Colab GPU runs."
        )
    if not tier1:
        tier1.append("Tier 1 (Autonomous Offload & Colab GPU Spine) is ready.")

    mcp = pools.get("notebook_and_colab_mcp", {})
    if not mcp.get("ready"):
        if not mcp.get("gcloud_installed"):
            tier2.append(
                "Optional Tier 2: install Google Cloud CLI (`gcloud`) if you want live Notebook/Colab MCP servers."
            )
        elif not mcp.get("adc_exists"):
            tier2.append(
                "Optional Tier 2: run `gcloud auth application-default login`, then `python fullstack.py enable-mcp`."
            )
        else:
            tier2.append(
                "Optional Tier 2: ADC is ready! Run `python fullstack.py enable-mcp` to create the isolated MCP venv and activate `mcp_config.json`."
            )
    else:
        tier2.append("Tier 2 (Optional GCP ADC MCP) is active.")

    if settings.get("stop_hook_mode") == "advisory":
        tier0.append(
            "Stop hook is currently `advisory`. Switch to auto-archive anytime via `python fullstack.py config --stop-mode auto`."
        )

    return {"tier0": tier0, "tier1": tier1, "tier2": tier2}


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_doctor(args: argparse.Namespace) -> int:
    home = get_fullstack_home()
    settings = load_settings()
    pools = detect_available_pools(settings, home=home)
    quota = get_quota_summary(home=home)
    next_steps = _build_doctor_next_steps(pools, settings)

    payload = {
        "status": "ok",
        "fullstack_home": str(home),
        "settings": settings,
        "pools": pools,
        "quota": quota,
        "next_steps": next_steps,
    }

    lines = [
        f"gemini-fullstack doctor ({home})",
        f"  hub_repo={settings.get('hub_repo') or '-'} | stop_hook_mode={settings.get('stop_hook_mode')} | default_offload={settings.get('default_offload_provider')}",
        "",
        "Quota Pools & Spine:",
    ]
    for name, info in pools.items():
        badge = "READY" if info.get("ready") else "NOT READY"
        tier = info.get("tier", "")
        extra = ""
        if name == "github_hub":
            extra = f"repo={info.get('hub_repo') or '-'}, auth={info.get('auth_source') or 'none'}"
        elif name == "aistudio_web":
            extra = f"mode={info.get('mode')}"
        elif name == "aistudio_api":
            extra = f"mode={info.get('mode')}, used={info.get('quota_used_today')}/{info.get('quota_soft_cap')}"
        elif name == "gemini_cli":
            extra = f"used={info.get('quota_used_today')}/{info.get('quota_soft_cap')}"
        elif name == "colab_gpu":
            extra = f"script={'yes' if info.get('script_exists') else 'no'}, url={'yes' if info.get('url_configured') else 'no'}"
        elif name == "gdrive_gdocs":
            extra = f"gdrive={'yes' if info.get('gdrive_plugin') else 'no'}, gdocs={'yes' if info.get('gdocs_plugin') else 'no'}"
        elif name == "notebook_and_colab_mcp":
            extra = f"adc={'yes' if info.get('adc_exists') else 'no'}, mcp_config={'active' if info.get('mcp_config_active') else 'inactive'}"
        lines.append(f"  [{badge:9}] {name:24} ({tier}) {extra}")

    lines.append("")
    lines.append(f"Daily Quota ({quota.get('date')}): counts={quota.get('counts', {})}")
    lines.append("")
    lines.append("Next Steps:")
    for tier_label, steps in next_steps.items():
        for step in steps:
            lines.append(f"  [{tier_label}] {step}")

    _emit(payload, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    updates: dict[str, Any] = {}
    if args.stop_mode is not None:
        updates["stop_hook_mode"] = args.stop_mode
    if args.hub_repo is not None:
        updates["hub_repo"] = args.hub_repo.strip() or None
    if args.hub_branch is not None:
        updates["hub_branch"] = args.hub_branch.strip()
    if args.memory_mode is not None:
        updates["memory_mode"] = args.memory_mode
    if args.obsidian_vault is not None:
        updates["obsidian_vault"] = args.obsidian_vault.strip() or None
    if args.handoff_mode is not None:
        updates["handoff_mode"] = args.handoff_mode
    if args.default_offload is not None:
        updates["default_offload_provider"] = args.default_offload
    if args.colab_bridge_path is not None:
        updates["colab_bridge_path"] = args.colab_bridge_path.strip() or None
    if args.handoffs_dir is not None:
        updates["handoffs_dir"] = args.handoffs_dir.strip() or None
    if args.drive_handoff_folder is not None:
        updates["drive_handoff_folder"] = args.drive_handoff_folder.strip()
    if args.drive_ml_hub_folder is not None:
        updates["drive_ml_hub_folder"] = args.drive_ml_hub_folder.strip()

    if updates:
        settings = update_settings(**updates)
        action = "updated"
    else:
        settings = load_settings()
        action = "loaded"

    payload = {
        "status": "ok",
        "action": action,
        "updated_keys": sorted(updates.keys()),
        "settings": settings,
    }
    lines = [f"Config ({action}):"]
    for key, val in settings.items():
        lines.append(f"  {key}: {val}")
    _emit(payload, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_init_or_register(args: argparse.Namespace, *, default_register_only: bool) -> int:
    repo_path = Path(args.repo).expanduser().resolve()
    project_name = args.project or repo_path.name
    if default_register_only:
        register_only = not bool(getattr(args, "write_ecosystem", False))
    else:
        register_only = bool(getattr(args, "register_only", False))

    entry = register_project(
        project=project_name,
        repo=repo_path,
        tag=args.tag,
        handoff_mode=args.handoff_mode,
        hub_repo=args.hub_repo,
        notebook_id=args.notebook_id,
        obsidian_vault=args.obsidian_vault,
        register_only=register_only,
    )

    hub_skeleton: dict[str, Any] | None = None
    if getattr(args, "ensure_hub", False) and entry.get("hub_repo"):
        settings = load_settings()
        client = GitHubHubClient(
            str(entry["hub_repo"]),
            branch=str(settings.get("hub_branch") or "main"),
        )
        hub_skeleton = client.ensure_hub_skeleton(dry_run=bool(getattr(args, "dry_run", False)))

    payload = {
        "status": "ok",
        "register_only": register_only,
        "ecosystem_file": str(repo_path / ".ecosystem.json") if not register_only else None,
        "project": entry,
        "hub_skeleton": hub_skeleton,
    }
    lines = [
        f"Project registered: {entry['project']} (slug={entry['slug']}, tag={entry['tag']})",
        f"  repo       : {entry['repo']}",
        f"  handoff_dir: {entry['handoff_dir']}",
        f"  hub_repo   : {entry.get('hub_repo') or '-'}",
        f"  ecosystem  : {'skipped (--register-only)' if register_only else str(repo_path / '.ecosystem.json')}",
    ]
    _emit(payload, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    home = get_fullstack_home()
    settings = load_settings()
    cwd_path = Path(args.cwd).expanduser().resolve()

    project_entry: dict[str, Any] | None = None
    if args.project:
        reg = load_registry()
        slug = slugify(args.project, field_name="project")
        project_entry = reg.get("projects", {}).get(slug)
    else:
        project_entry = find_project_for_path(cwd_path)

    pending_plans: list[str] = []
    if project_entry and project_entry.get("handoff_dir"):
        hdir = Path(str(project_entry["handoff_dir"]))
        if hdir.is_dir():
            pending_plans = sorted(
                str(p) for p in hdir.glob("*.md") if p.is_file()
            )

    pending_runcards_dir = home / "pending_runcards"
    pending_runcards: list[str] = []
    if pending_runcards_dir.is_dir():
        pending_runcards = sorted(
            str(p) for p in pending_runcards_dir.glob("*.json") if p.is_file()
        )

    quota = get_quota_summary(home=home)
    recent_telemetry = _read_recent_telemetry(home, limit=args.telemetry_limit)

    payload = {
        "status": "ok",
        "cwd": str(cwd_path),
        "project": project_entry,
        "pending_plans": pending_plans,
        "pending_runcards": pending_runcards,
        "settings_summary": {
            "hub_repo": settings.get("hub_repo"),
            "handoff_mode": settings.get("handoff_mode"),
            "stop_hook_mode": settings.get("stop_hook_mode"),
            "default_offload_provider": settings.get("default_offload_provider"),
        },
        "quota": quota,
        "recent_telemetry": recent_telemetry,
    }

    lines = [
        f"Status for {cwd_path}",
        f"  Active project  : {project_entry['project']} ({project_entry['slug']})"
        if project_entry
        else "  Active project  : (none registered for this path)",
        f"  Pending plans   : {len(pending_plans)}",
        f"  Pending runcards: {len(pending_runcards)}",
        f"  Stop hook mode  : {settings.get('stop_hook_mode')}",
        f"  Quota ({quota.get('date')}): {quota.get('counts', {})}",
        f"  Recent telemetry: {len(recent_telemetry)} event(s)",
    ]
    for plan in pending_plans:
        lines.append(f"    plan: {plan}")
    _emit(payload, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    settings = load_settings()
    registry = load_registry()
    cwd_path = Path(args.cwd).expanduser().resolve()
    active_proj = find_project_for_path(cwd_path)
    hub_repo = _resolve_hub_repo(args.hub_repo, active_proj, settings)
    if not hub_repo:
        raise RuntimeError(
            "No GitHub Hub repo configured. Pass `--hub-repo owner/repo` or run "
            "`python fullstack.py config --hub-repo owner/repo`."
        )

    branch = args.branch or str(settings.get("hub_branch") or "main")
    dest_base = Path(args.dest).expanduser() if args.dest else Path(settings["handoffs_dir"])
    project_slug = slugify(args.project, field_name="project") if args.project else None

    client = GitHubHubClient(hub_repo, branch=branch)
    result = client.pull_plans(
        dest_base,
        registry=registry,
        status_filter=args.status,
        project_slug=project_slug,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        append_telemetry(
            {
                "event": "pull_plans",
                "hub_repo": hub_repo,
                "project_slug": project_slug,
                "status_filter": args.status,
            }
        )

    payload = {
        "status": "dry_run" if args.dry_run else "ok",
        "hub_repo": hub_repo,
        "branch": branch,
        "dest_base": str(dest_base),
        "result": result,
    }
    _emit(payload, as_json=_is_json_mode(args))
    return 0


def _cmd_push_snapshot(args: argparse.Namespace) -> int:
    settings = load_settings()
    cwd_path = Path(args.cwd).expanduser().resolve()
    if args.project:
        explicit_slug = slugify(args.slug or args.project, field_name="project")
        reg_projects = load_registry().get("projects", {})
        active_proj = reg_projects.get(explicit_slug)
        project_name = args.project
        slug = explicit_slug
    else:
        active_proj = find_project_for_path(cwd_path)
        project_name = active_proj["project"] if active_proj else cwd_path.name
        slug = (
            slugify(args.slug, field_name="slug")
            if args.slug
            else (active_proj["slug"] if active_proj else slugify(project_name, field_name="project"))
        )
    tag = args.tag or (active_proj.get("tag") if active_proj else None) or "-"
    hub_repo = _resolve_hub_repo(args.hub_repo, active_proj, settings)
    if not hub_repo:
        raise RuntimeError(
            "No GitHub Hub repo configured. Pass `--hub-repo owner/repo` or run "
            "`python fullstack.py config --hub-repo owner/repo`."
        )

    if args.file:
        content = Path(args.file).expanduser().read_text(encoding="utf-8")
    elif args.content is not None:
        content = args.content
    elif args.stdin:
        content = sys.stdin.read()
    else:
        raise ValueError("Provide snapshot markdown via --file, --content, or --stdin.")

    validate_snapshot_content(content)
    git_sha = args.git_sha or _detect_git_sha(cwd_path)
    branch = args.branch or str(settings.get("hub_branch") or "main")

    client = GitHubHubClient(hub_repo, branch=branch)
    result = client.push_snapshot(
        project=project_name,
        slug=slug,
        content=content,
        tag=tag,
        git_sha=git_sha,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        append_telemetry(
            {
                "event": "push_snapshot",
                "hub_repo": hub_repo,
                "project": project_name,
                "slug": slug,
                "git_sha": git_sha,
            }
        )

    payload = {
        "status": "dry_run" if args.dry_run else "ok",
        "hub_repo": hub_repo,
        "project": project_name,
        "slug": slug,
        "tag": tag,
        "git_sha": git_sha,
        "result": result,
    }
    _emit(payload, as_json=_is_json_mode(args))
    return 0


def _cmd_log_run(args: argparse.Namespace) -> int:
    home = get_fullstack_home()
    settings = load_settings()
    cwd_path = Path(args.cwd).expanduser().resolve()
    active_proj = find_project_for_path(cwd_path)

    if args.file:
        raw = json.loads(Path(args.file).expanduser().read_text(encoding="utf-8"))
        card = validate_run_card(raw)
    else:
        project_raw = args.project or (active_proj["slug"] if active_proj else None)
        if not project_raw:
            raise ValueError(
                "Missing --project (and no registered project found for --cwd)."
            )
        project_slug = slugify(project_raw, field_name="project")
        run_id = args.run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        metrics = _parse_metric_pairs(args.metric)
        card = build_run_card(
            project=project_slug,
            run_id=run_id,
            metrics=metrics,
            kind=args.kind,
            gpu=args.gpu,
            elapsed_sec=args.elapsed_sec,
            artifacts=args.artifact or [],
            drive_url=args.drive_url,
            drive_path=args.drive_path,
            notes=args.notes or "",
        )

    local_dir = home / "pending_runcards"
    local_path: Path | None = None
    if not args.dry_run:
        local_path = write_run_card_local(card, local_dir)

    hub_repo = _resolve_hub_repo(args.hub_repo, active_proj, settings)
    hub_result: dict[str, Any] | None = None
    if not args.local_only and hub_repo:
        branch = args.branch or str(settings.get("hub_branch") or "main")
        client = GitHubHubClient(hub_repo, branch=branch)
        hub_result = client.push_run_card(card, dry_run=args.dry_run)

    if not args.dry_run:
        append_telemetry(
            {
                "event": "log_run",
                "project": card["project"],
                "run_id": card["run_id"],
                "kind": card["kind"],
                "pushed_to_hub": bool(hub_result),
            },
            home=home,
        )

    payload = {
        "status": "dry_run" if args.dry_run else "ok",
        "card": card,
        "local_path": str(local_path) if local_path else None,
        "hub_repo": hub_repo if not args.local_only else None,
        "hub_result": hub_result,
    }
    lines = [
        f"Run Card logged: {card['project']} / {card['run_id']} (kind={card['kind']})",
        f"  local : {local_path if local_path else '(dry-run)'}",
        f"  hub   : {hub_repo if (hub_repo and not args.local_only) else 'skipped'}",
        f"  metrics: {card['metrics']}",
    ]
    _emit(payload, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_offload(args: argparse.Namespace) -> int:
    settings = load_settings()
    cwd_path = Path(args.cwd).expanduser().resolve()
    active_proj = find_project_for_path(cwd_path)

    if args.prompt_file:
        prompt_text = Path(args.prompt_file).expanduser().read_text(encoding="utf-8")
    elif args.prompt is not None:
        prompt_text = args.prompt
    else:
        raise ValueError("Provide a prompt via --prompt or --prompt-file.")

    json_schema: dict[str, Any] | None = None
    if args.json_schema:
        schema_candidate = Path(args.json_schema).expanduser()
        if schema_candidate.is_file():
            json_schema = json.loads(schema_candidate.read_text(encoding="utf-8"))
        else:
            json_schema = json.loads(args.json_schema)

    provider = args.provider or str(settings.get("default_offload_provider") or "auto")
    project_name = args.project or (active_proj["slug"] if active_proj else None)
    input_paths = [Path(p) for p in (args.input or [])]
    out_path = Path(args.out) if args.out else None

    result = offload_task(
        prompt_text,
        provider=provider,
        task_type=args.task_type,
        input_files=input_paths or None,
        model=args.model,
        json_schema=json_schema,
        project=project_name,
        out_path=out_path,
        dry_run=args.dry_run,
        push_to_hub=args.push_to_hub,
        settings=settings,
    )

    lines = [
        f"Offload [{result['status'].upper()}] provider={result['provider']} ({result.get('selection_reason', '')})"
    ]
    if result.get("dry_run"):
        lines.append(f"  preview : {result.get('preview_action')}")
    elif result["provider"] == "aistudio-web":
        lines.append(f"  packet  : {result.get('packet_path')}")
        if result.get("hub_upload"):
            lines.append("  hub     : uploaded")
        lines.append("")
        lines.append(str(result.get("instructions", "")))
    else:
        if result.get("out_path"):
            lines.append(f"  saved   : {result['out_path']}")
        lines.append("")
        lines.append(str(result.get("response", "")))

    _emit(result, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_detour(args: argparse.Namespace) -> int:
    home = get_fullstack_home()
    settings = load_settings()
    cwd_path = Path(args.cwd).expanduser().resolve()
    active_proj = find_project_for_path(cwd_path)

    project_name = args.project or (active_proj["project"] if active_proj else cwd_path.name)
    proj_slug = (
        active_proj["slug"]
        if (active_proj and not args.project)
        else slugify(project_name, field_name="project")
    )

    if args.body_file:
        body = Path(args.body_file).expanduser().read_text(encoding="utf-8")
    elif args.body is not None:
        body = args.body
    else:
        raise ValueError("Provide research detour question/context via --question/--body or --body-file.")

    # Secret scan body and all input files BEFORE generating packet or pushing snapshot
    body_findings = scan_secrets(body)
    if body_findings:
        raise LintError(
            "Refusing to create detour packet: secret pattern(s) detected in body: "
            + ", ".join(body_findings)
        )

    context_files: list[Path] = []
    for raw_in in args.input or []:
        p = Path(raw_in).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Detour context file not found: {p}")
        text = p.read_bytes().decode("utf-8", errors="replace")
        findings = scan_secrets(text)
        if findings:
            raise LintError(
                f"Refusing to create detour packet: secret pattern(s) detected in {p.name}: "
                + ", ".join(findings)
            )
        context_files.append(p)

    out_dir = (
        Path(args.out_dir).expanduser()
        if args.out_dir
        else (home / "offloads" / proj_slug)
    )

    packet: dict[str, Any] | None = None
    packet_path: str | None = None
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        packet = prepare_notebook_source_packet(
            project=project_name,
            title=args.title,
            body=body,
            context_files=context_files or None,
            out_dir=out_dir,
        )
        for key in ("path", "packet_path", "file_path"):
            val = packet.get(key)
            if val:
                packet_path = str(val)
                break

    snapshot_result: dict[str, Any] | None = None
    hub_repo = _resolve_hub_repo(args.hub_repo, active_proj, settings)
    if args.push_snapshot:
        if not hub_repo:
            raise RuntimeError(
                "--push-snapshot requires a configured hub_repo (`--hub-repo` or `config --hub-repo`)."
            )
        if args.snapshot_file:
            snap_md = Path(args.snapshot_file).expanduser().read_text(encoding="utf-8")
        else:
            git_sha = _detect_git_sha(cwd_path) or "unknown"
            snap_md = (
                f"# {project_name} — Research Detour Snapshot\n\n"
                f"- **Detour Title:** {args.title}\n"
                f"- **Git SHA:** `{git_sha}`\n"
                f"- **Context Files:** {len(context_files)}\n\n"
                f"## Research Question\n\n{body.strip()[:2000]}\n"
            )
        validate_snapshot_content(snap_md)
        tag = (active_proj.get("tag") if active_proj else None) or "-"
        branch = args.branch or str(settings.get("hub_branch") or "main")
        client = GitHubHubClient(hub_repo, branch=branch)
        snapshot_result = client.push_snapshot(
            project=project_name,
            slug=proj_slug,
            content=snap_md,
            tag=tag,
            git_sha=_detect_git_sha(cwd_path),
            dry_run=args.dry_run,
        )

    quota: dict[str, Any] | None = None
    if not args.dry_run:
        quota = record_quota_event(
            "notebook",
            "detour",
            {
                "project": proj_slug,
                "title": args.title,
                "packet_path": packet_path,
                "pushed_snapshot": bool(snapshot_result),
            },
            home=home,
        )
        append_telemetry(
            {
                "event": "notebook_detour",
                "project": proj_slug,
                "title": args.title,
                "pushed_snapshot": bool(snapshot_result),
            },
            home=home,
        )

    return_instructions = [
        f"1. Upload the research source packet to Gemini Notebook / NotebookLM: {packet_path or str(out_dir)}",
        "2. Run grounded research across your sources and papers.",
        "3. Return to Antigravity in one of two ways:",
        "   - Short fix: paste the concise findings/patch directly into Antigravity chat.",
        f"   - Full plan: save an approved Markdown plan to GitHub Hub `projects/{proj_slug}/inbox/` (or Drive handoff folder) and run `python fullstack.py pull`.",
    ]

    payload = {
        "status": "dry_run" if args.dry_run else "ok",
        "dry_run": args.dry_run,
        "project": project_name,
        "slug": proj_slug,
        "title": args.title,
        "packet_path": packet_path,
        "packet": packet,
        "snapshot_result": snapshot_result,
        "quota": quota,
        "return_instructions": return_instructions,
    }
    lines = [
        f"Notebook Detour [{payload['status'].upper()}]: {project_name} — {args.title}",
        f"  packet   : {packet_path or '(dry-run: ' + str(out_dir) + ')'}",
        f"  snapshot : {'pushed to ' + str(hub_repo) if snapshot_result else 'not pushed (pass --push-snapshot to sync Hub)'}",
        "",
        "Return Instructions:",
        *("  " + line for line in return_instructions),
    ]
    _emit(payload, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0


def _cmd_hygiene(args: argparse.Namespace) -> int:
    settings = load_settings()
    handoffs_root = (
        Path(args.handoffs_dir).expanduser()
        if args.handoffs_dir
        else Path(settings["handoffs_dir"])
    )
    result = run_hygiene(
        handoffs_root,
        max_age_days=args.max_age_days,
        dry_run=args.dry_run,
    )
    payload = {
        "status": "dry_run" if args.dry_run else "ok",
        "handoffs_root": str(handoffs_root),
        "max_age_days": args.max_age_days,
        "result": result,
    }
    _emit(payload, as_json=_is_json_mode(args))
    return 0


def _cmd_enable_mcp(args: argparse.Namespace) -> int:
    outcome = setup_adc_mcp(
        plugin_dir=Path(args.plugin_dir) if args.plugin_dir else None,
        venv_dir=Path(args.venv_dir) if args.venv_dir else None,
        gcp_project=args.gcp_project,
        dry_run=args.dry_run,
        force=args.force,
        skip_install=args.skip_install,
    )

    prereqs = outcome["prerequisites"]
    lines = [
        f"Enable GCP ADC MCP [{outcome['status'].upper()}]",
        f"  gcloud CLI : {'found (' + str(prereqs['gcloud_binary']) + ')' if prereqs['gcloud_installed'] else 'MISSING'}",
        f"  ADC file   : {prereqs['adc_file']} ({'found' if prereqs['adc_exists'] else 'MISSING'})",
        f"  Venv dir   : {outcome['venv_dir']}",
        f"  MCP config : {outcome['mcp_config_path']}",
    ]
    if outcome.get("error"):
        lines.append(f"  Error      : {outcome['error']}")
    for step in prereqs.get("next_steps", []):
        lines.append(f"  Next step  : {step}")

    _emit(outcome, as_json=_is_json_mode(args), pretty_lines=lines)
    return 0 if outcome["status"] in {"ok", "dry_run"} else 1


# ---------------------------------------------------------------------------
# Parser construction and main()
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fullstack",
        description="Gemini Full-Stack Closed-Loop Orchestrator CLI.",
    )
    _add_json_flag(parser, is_root=True)
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doctor = sub.add_parser(
        "doctor",
        help="Check quota pools, spine tools, settings, and Tier 0/1/2 readiness.",
    )
    _add_json_flag(p_doctor)
    p_doctor.set_defaults(func=_cmd_doctor)

    # config
    p_config = sub.add_parser(
        "config",
        help="Inspect or update persistent gemini-fullstack settings.",
    )
    _add_json_flag(p_config)
    p_config.add_argument("--stop-mode", choices=["advisory", "auto"], default=None)
    p_config.add_argument("--hub-repo", default=None)
    p_config.add_argument("--hub-branch", default=None)
    p_config.add_argument("--memory-mode", choices=["markdown", "obsidian"], default=None)
    p_config.add_argument("--obsidian-vault", default=None)
    p_config.add_argument("--handoff-mode", choices=["1A-github", "1B"], default=None)
    p_config.add_argument(
        "--default-offload",
        choices=["auto", "gemini-cli", "aistudio-api", "aistudio-web"],
        default=None,
    )
    p_config.add_argument("--colab-bridge-path", default=None)
    p_config.add_argument("--handoffs-dir", default=None)
    p_config.add_argument("--drive-handoff-folder", default=None)
    p_config.add_argument("--drive-ml-hub-folder", default=None)
    p_config.set_defaults(func=_cmd_config)

    # init
    p_init = sub.add_parser(
        "init",
        help="Initialize and register a project (writes .ecosystem.json unless --register-only).",
    )
    _add_json_flag(p_init)
    p_init.add_argument("--project", default=None, help="Project display name (default: repo dir name).")
    p_init.add_argument("--repo", "--cwd", dest="repo", default=os.getcwd(), help="Project repository path.")
    p_init.add_argument("--tag", default=None)
    p_init.add_argument("--handoff-mode", choices=["1A-github", "1B"], default=None)
    p_init.add_argument("--hub-repo", default=None)
    p_init.add_argument("--notebook-id", default=None)
    p_init.add_argument("--obsidian-vault", default=None)
    p_init.add_argument("--register-only", action="store_true", help="Skip writing .ecosystem.json and local dirs.")
    p_init.add_argument("--ensure-hub", action="store_true", help="Also ensure GitHub Hub skeleton directories exist.")
    p_init.add_argument("--dry-run", action="store_true")
    p_init.set_defaults(func=lambda a: _cmd_init_or_register(a, default_register_only=False))

    # register
    p_reg = sub.add_parser(
        "register",
        help="Register a project in projects.json (pass --write-ecosystem to also write .ecosystem.json).",
    )
    _add_json_flag(p_reg)
    p_reg.add_argument("--project", default=None, help="Project display name (default: repo dir name).")
    p_reg.add_argument("--repo", "--cwd", dest="repo", default=os.getcwd(), help="Project repository path.")
    p_reg.add_argument("--tag", default=None)
    p_reg.add_argument("--handoff-mode", choices=["1A-github", "1B"], default=None)
    p_reg.add_argument("--hub-repo", default=None)
    p_reg.add_argument("--notebook-id", default=None)
    p_reg.add_argument("--obsidian-vault", default=None)
    p_reg.add_argument(
        "--write-ecosystem",
        action="store_true",
        help="Also create local handoff dirs and write .ecosystem.json into the repo.",
    )
    p_reg.set_defaults(func=lambda a: _cmd_init_or_register(a, default_register_only=True))

    # status
    p_status = sub.add_parser(
        "status",
        help="Show active project, pending local plans/run cards, quota summary, and recent telemetry.",
    )
    _add_json_flag(p_status)
    p_status.add_argument("--cwd", default=os.getcwd())
    p_status.add_argument("--project", default=None)
    p_status.add_argument("--telemetry-limit", type=int, default=5)
    p_status.set_defaults(func=_cmd_status)

    # pull
    p_pull = sub.add_parser(
        "pull",
        help="Pull approved plans from GitHub Hub inbox into local handoffs directory.",
    )
    _add_json_flag(p_pull)
    p_pull.add_argument("--cwd", default=os.getcwd())
    p_pull.add_argument("--hub-repo", default=None)
    p_pull.add_argument("--branch", default=None)
    p_pull.add_argument("--project", default=None)
    p_pull.add_argument("--status", default="approved")
    p_pull.add_argument("--dest", default=None)
    p_pull.add_argument("--dry-run", action="store_true")
    p_pull.set_defaults(func=_cmd_pull)

    # push-snapshot
    p_snap = sub.add_parser(
        "push-snapshot",
        help="Validate and push a project status snapshot to GitHub Hub.",
    )
    _add_json_flag(p_snap)
    p_snap.add_argument("--cwd", default=os.getcwd())
    p_snap.add_argument("--project", default=None)
    p_snap.add_argument("--slug", default=None)
    p_snap.add_argument("--file", default=None, help="Path to snapshot markdown file.")
    p_snap.add_argument("--content", default=None, help="Inline snapshot markdown text.")
    p_snap.add_argument("--stdin", action="store_true", help="Read snapshot markdown from stdin.")
    p_snap.add_argument("--tag", default=None)
    p_snap.add_argument("--git-sha", default=None, help="Git short SHA (auto-detected if omitted).")
    p_snap.add_argument("--hub-repo", default=None)
    p_snap.add_argument("--branch", default=None)
    p_snap.add_argument("--dry-run", action="store_true")
    p_snap.set_defaults(func=_cmd_push_snapshot)

    # log-run
    p_run = sub.add_parser(
        "log-run",
        help="Validate, save locally, and optionally push a structured Run Card.",
    )
    _add_json_flag(p_run)
    p_run.add_argument("--cwd", default=os.getcwd())
    p_run.add_argument("--file", default=None, help="Path to existing Run Card JSON file.")
    p_run.add_argument("--project", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--kind", choices=sorted(VALID_KINDS), default="python")
    p_run.add_argument("--gpu", default=None)
    p_run.add_argument("--elapsed-sec", type=float, default=None)
    p_run.add_argument("--metric", action="append", default=[], help="Repeatable key=val numeric metric.")
    p_run.add_argument("--artifact", action="append", default=[], help="Repeatable relative artifact filename.")
    p_run.add_argument("--drive-path", default=None)
    p_run.add_argument("--drive-url", default=None)
    p_run.add_argument("--notes", default="")
    p_run.add_argument("--hub-repo", default=None)
    p_run.add_argument("--branch", default=None)
    p_run.add_argument("--local-only", action="store_true", help="Save locally only; skip GitHub Hub upload.")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=_cmd_log_run)

    # offload
    p_off = sub.add_parser(
        "offload",
        help="Secret-scan and offload a task to gemini-cli, aistudio-api, or aistudio-web.",
    )
    _add_json_flag(p_off)
    p_off.add_argument("--cwd", default=os.getcwd())
    p_off.add_argument("--prompt", default=None)
    p_off.add_argument("--prompt-file", default=None)
    p_off.add_argument("--input", action="append", default=[], help="Repeatable input file path.")
    p_off.add_argument(
        "--provider",
        choices=["auto", "gemini-cli", "aistudio-api", "aistudio-web"],
        default=None,
    )
    p_off.add_argument("--task-type", default="general")
    p_off.add_argument("--model", default=None)
    p_off.add_argument("--json-schema", default=None, help="JSON schema file path or inline JSON.")
    p_off.add_argument("--project", default=None)
    p_off.add_argument("--out", default=None)
    p_off.add_argument("--push-to-hub", action="store_true")
    p_off.add_argument("--dry-run", action="store_true")
    p_off.set_defaults(func=_cmd_offload)

    # detour
    p_detour = sub.add_parser(
        "detour",
        help="Package a Gemini Notebook research detour packet (and optionally push a Hub snapshot).",
    )
    _add_json_flag(p_detour)
    p_detour.add_argument("--cwd", default=os.getcwd())
    p_detour.add_argument("--project", default=None)
    p_detour.add_argument("--title", default="Research Detour")
    p_detour.add_argument("--question", "--body", dest="body", default=None)
    p_detour.add_argument("--body-file", default=None)
    p_detour.add_argument("--input", action="append", default=[], help="Repeatable context file path.")
    p_detour.add_argument("--out-dir", default=None)
    p_detour.add_argument("--push-snapshot", action="store_true")
    p_detour.add_argument("--snapshot-file", default=None)
    p_detour.add_argument("--hub-repo", default=None)
    p_detour.add_argument("--branch", default=None)
    p_detour.add_argument("--dry-run", action="store_true")
    p_detour.set_defaults(func=_cmd_detour)

    # hygiene
    p_hyg = sub.add_parser(
        "hygiene",
        help="Archive stale handoff plans and clean up handoffs root.",
    )
    _add_json_flag(p_hyg)
    p_hyg.add_argument("--handoffs-dir", default=None)
    p_hyg.add_argument("--max-age-days", type=int, default=14)
    p_hyg.add_argument("--dry-run", action="store_true")
    p_hyg.set_defaults(func=_cmd_hygiene)

    # enable-mcp
    p_mcp = sub.add_parser(
        "enable-mcp",
        help="Create isolated GCP ADC MCP venv (google-auth + httpx) and activate mcp_config.json.",
    )
    _add_json_flag(p_mcp)
    p_mcp.add_argument("--plugin-dir", default=None)
    p_mcp.add_argument("--venv-dir", default=None)
    p_mcp.add_argument("--gcp-project", default=None)
    p_mcp.add_argument("--force", action="store_true")
    p_mcp.add_argument("--skip-install", action="store_true")
    p_mcp.add_argument("--dry-run", action="store_true")
    p_mcp.set_defaults(func=_cmd_enable_mcp)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = _is_json_mode(args)
    try:
        return int(args.func(args))
    except (LintError, RunCardError, ValueError, FileNotFoundError, RuntimeError) as exc:
        if as_json:
            print(
                json.dumps(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                    indent=2,
                )
            )
        else:
            print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
