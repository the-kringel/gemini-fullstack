"""Quota pool detection and multi-provider task offloading for gemini-fullstack.

Pure Python >=3.10 standard library ONLY.

Detects all 6 quota pools plus spine tools:
1. ``github_hub`` — ``gh`` CLI, auth status / token, configured ``hub_repo``.
2. ``gdrive_gdocs`` — installed ``gdrive`` and ``gdocs`` Antigravity plugins.
3. ``colab_gpu`` — ``colab-gpu-bridge`` script + ``~/.gemini/colab_gpu_bridge.json``.
4. ``gemini_cli`` — ``@google/gemini-cli`` (``gemini`` binary) Google account quota.
5. ``aistudio_api`` — ``GEMINI_API_KEY`` env var and/or ``gemini-api`` CLI binary.
6. ``aistudio_web`` — always ready (Google AI Studio web app + AI Pro / Drive / Hub).
7. ``notebook_and_colab_mcp`` — optional Tier 2 GCP ADC + ``mcp_config.json``.

Every offload path scans the prompt and all attached input files with
``core.linter.scan_secrets`` BEFORE sending anything externally.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.parse
import urllib.request

from core.config import (
    get_fullstack_home,
    get_quota_summary,
    load_settings,
    record_quota_event,
    slugify,
)
from core.drive_bridge import prepare_aistudio_web_packet
from core.github_hub import GitHubHubClient
from core.linter import LintError, scan_secrets
from mcp_proxies.adc_mcp_proxy import resolve_adc_file_path

VALID_PROVIDERS = frozenset({"auto", "gemini-cli", "aistudio-api", "aistudio-web"})
DEFAULT_AISTUDIO_API_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_SUBPROCESS_TIMEOUT = 180
DEFAULT_HTTP_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 3
RETRYABLE_HTTP_STATUSES = frozenset({429, 503})
WINDOWS_CMDLINE_SAFE_CHARS = 20_000

DEFAULT_SOFT_CAPS: dict[str, int] = {
    "gemini_cli": 900,
    "aistudio_api": 200,
    "aistudio_web": 1000,
}

GEMINI_CLI_PREFERRED_TASKS = frozenset(
    {
        "general",
        "text",
        "code",
        "review",
        "refactor",
        "test",
        "docs",
        "debug",
        "summarize",
        "plan",
    }
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _gemini_config_root() -> Path:
    return Path.home() / ".gemini"


def _resolve_soft_cap(settings: Mapping[str, Any], pool_key: str) -> int | None:
    caps = settings.get("daily_quota_soft_caps")
    if isinstance(caps, Mapping) and pool_key in caps:
        val = caps[pool_key]
        if isinstance(val, (int, float)) and val >= 0:
            return int(val)
    return DEFAULT_SOFT_CAPS.get(pool_key)


def _check_gh_auth(gh_bin: str | None, env: Mapping[str, str]) -> tuple[bool, str | None]:
    if env.get("GITHUB_TOKEN", "").strip():
        return True, "GITHUB_TOKEN"
    if env.get("GH_TOKEN", "").strip():
        return True, "GH_TOKEN"
    if not gh_bin:
        return False, None
    try:
        proc = subprocess.run(
            [gh_bin, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return True, "gh-cli"
    except (OSError, subprocess.SubprocessError):
        return False, None
    return False, None


def _default_colab_script_path(gemini_root: Path) -> Path:
    return (
        gemini_root
        / "config"
        / "plugins"
        / "colab-gpu-bridge"
        / "skills"
        / "colab-gpu-bridge"
        / "scripts"
        / "colab_bridge.py"
    )


def _find_active_mcp_config(gemini_root: Path) -> tuple[bool, Path]:
    repo_cfg = REPO_ROOT / "mcp_config.json"
    if repo_cfg.exists():
        return True, repo_cfg
    installed_cfg = (
        gemini_root / "config" / "plugins" / "gemini-fullstack" / "mcp_config.json"
    )
    if installed_cfg.exists():
        return True, installed_cfg
    return False, repo_cfg


def detect_available_pools(
    settings: dict[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Detect structured readiness across all 6 quota pools and spine tools."""
    fullstack_home = home if home is not None else get_fullstack_home()
    cfg = (
        load_settings(path=fullstack_home / "settings.json" if home is not None else None)
        if settings is None
        else dict(settings)
    )
    env_map = os.environ if env is None else env
    gemini_root = _gemini_config_root()
    quota_summary = get_quota_summary(home=fullstack_home)
    counts = quota_summary.get("counts", {}) if isinstance(quota_summary, Mapping) else {}

    # 1. GitHub Hub
    gh_bin = shutil.which("gh")
    gh_authed, auth_source = _check_gh_auth(gh_bin, env_map)
    hub_repo = (cfg.get("hub_repo") or "").strip() or None
    github_hub_info: dict[str, Any] = {
        "ready": bool(gh_authed and hub_repo),
        "tier": "spine",
        "cli_installed": bool(gh_bin),
        "cli_binary": gh_bin,
        "authenticated": gh_authed,
        "auth_source": auth_source,
        "hub_repo": hub_repo,
        "hub_branch": cfg.get("hub_branch", "main"),
    }

    # 2. Google Drive & Docs plugins
    plugins_dir = gemini_root / "config" / "plugins"
    gdrive_dir = plugins_dir / "gdrive"
    gdocs_dir = plugins_dir / "gdocs"
    gdrive_exists = gdrive_dir.exists()
    gdocs_exists = gdocs_dir.exists()
    gdrive_gdocs_info: dict[str, Any] = {
        "ready": bool(gdrive_exists and gdocs_exists),
        "partial": bool(gdrive_exists or gdocs_exists),
        "tier": "tier0",
        "gdrive_plugin": gdrive_exists,
        "gdocs_plugin": gdocs_exists,
        "gdrive_path": str(gdrive_dir),
        "gdocs_path": str(gdocs_dir),
    }

    # 3. Colab GPU Bridge
    configured_bridge = (cfg.get("colab_bridge_path") or "").strip()
    colab_script = (
        Path(configured_bridge).expanduser()
        if configured_bridge
        else _default_colab_script_path(gemini_root)
    )
    colab_cfg_path = gemini_root / "colab_gpu_bridge.json"
    colab_url_configured = False
    colab_token_present = False
    colab_config_error: str | None = None
    if colab_cfg_path.exists():
        try:
            raw_colab = json.loads(colab_cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw_colab, dict):
                colab_url_configured = bool(
                    isinstance(raw_colab.get("url"), str)
                    and raw_colab["url"].strip()
                )
                colab_token_present = bool(
                    isinstance(raw_colab.get("token"), str)
                    and raw_colab["token"].strip()
                )
        except (OSError, json.JSONDecodeError) as exc:
            colab_config_error = str(exc)

    colab_gpu_info: dict[str, Any] = {
        "ready": bool(colab_script.exists() and colab_url_configured),
        "tier": "tier1",
        "script_exists": colab_script.exists(),
        "script_path": str(colab_script),
        "config_exists": colab_cfg_path.exists(),
        "config_path": str(colab_cfg_path),
        "url_configured": colab_url_configured,
        "token_configured": colab_token_present,
    }
    if colab_config_error:
        colab_gpu_info["config_error"] = colab_config_error

    # 4. Gemini CLI (@google/gemini-cli Google account quota)
    gemini_bin = shutil.which("gemini")
    gemini_used = int(counts.get("gemini_cli", 0) or 0)
    gemini_cap = _resolve_soft_cap(cfg, "gemini_cli")
    gemini_under_cap = gemini_cap is None or gemini_used < gemini_cap
    gemini_cli_info: dict[str, Any] = {
        "ready": bool(gemini_bin),
        "tier": "tier1",
        "installed": bool(gemini_bin),
        "binary": gemini_bin,
        "quota_used_today": gemini_used,
        "quota_soft_cap": gemini_cap,
        "under_cap": gemini_under_cap,
    }

    # 5. Google AI Studio API (GEMINI_API_KEY + gemini-api CLI)
    api_key_set = bool(env_map.get("GEMINI_API_KEY", "").strip())
    gemini_api_bin = shutil.which("gemini-api")
    api_used = int(counts.get("aistudio_api", 0) or 0)
    api_cap = _resolve_soft_cap(cfg, "aistudio_api")
    api_under_cap = api_cap is None or api_used < api_cap
    api_mode = (
        "gemini-api-cli"
        if gemini_api_bin
        else ("http-stdlib" if api_key_set else "unconfigured")
    )
    aistudio_api_info: dict[str, Any] = {
        "ready": bool(api_key_set or gemini_api_bin),
        "tier": "tier1",
        "api_key_set": api_key_set,
        "cli_installed": bool(gemini_api_bin),
        "cli_binary": gemini_api_bin,
        "mode": api_mode,
        "default_model": env_map.get("GEMINI_OFFLOAD_MODEL", "").strip()
        or DEFAULT_AISTUDIO_API_MODEL,
        "quota_used_today": api_used,
        "quota_soft_cap": api_cap,
        "under_cap": api_under_cap,
    }

    # 6. Google AI Studio Web (always ready via AI Pro + Drive/GitHub handoff)
    web_used = int(counts.get("aistudio_web", 0) or 0)
    aistudio_web_info: dict[str, Any] = {
        "ready": True,
        "tier": "tier0",
        "mode": "web-pro-drive-github",
        "requires_api_key": False,
        "quota_used_today": web_used,
        "description": (
            "Generates a clean Markdown packet for Google AI Studio web app "
            "(AI Pro subscription), Drive, or GitHub Hub handoff."
        ),
    }

    # 7. Optional Tier 2 GCP ADC MCP (Gemini Notebook & Colab MCP)
    gcloud_bin = shutil.which("gcloud")
    adc_file = resolve_adc_file_path(env=env_map)
    adc_exists = adc_file.exists()
    mcp_active, mcp_config_path = _find_active_mcp_config(gemini_root)
    mcp_venv_dir = fullstack_home / "mcp_venv"
    notebook_and_colab_mcp_info: dict[str, Any] = {
        "ready": bool(adc_exists and mcp_active),
        "tier": "tier2",
        "gcloud_installed": bool(gcloud_bin),
        "gcloud_binary": gcloud_bin,
        "adc_file": str(adc_file),
        "adc_exists": adc_exists,
        "mcp_config_active": mcp_active,
        "mcp_config_path": str(mcp_config_path),
        "venv_exists": mcp_venv_dir.exists(),
        "venv_path": str(mcp_venv_dir),
    }

    return {
        "github_hub": github_hub_info,
        "gdrive_gdocs": gdrive_gdocs_info,
        "colab_gpu": colab_gpu_info,
        "gemini_cli": gemini_cli_info,
        "aistudio_api": aistudio_api_info,
        "aistudio_web": aistudio_web_info,
        "notebook_and_colab_mcp": notebook_and_colab_mcp_info,
    }


def _read_and_scan_inputs(
    prompt: str,
    input_files: list[Path] | None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Read input files and scan both prompt and file contents for secrets."""
    prompt_findings = scan_secrets(prompt)
    if prompt_findings:
        raise LintError(
            "Refusing to offload: secret pattern(s) detected in prompt: "
            + ", ".join(prompt_findings)
        )

    resolved_paths: list[Path] = []
    file_contents: list[tuple[Path, str]] = []
    for raw_path in input_files or []:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Input path is not a file: {path}")
        text = path.read_bytes().decode("utf-8", errors="replace")
        findings = scan_secrets(text)
        if findings:
            raise LintError(
                f"Refusing to offload: secret pattern(s) detected in {path.name}: "
                + ", ".join(findings)
            )
        resolved_paths.append(path)
        file_contents.append((path, text))

    return resolved_paths, file_contents


def _compose_prompt_with_files(
    prompt: str,
    file_contents: list[tuple[Path, str]],
) -> str:
    if not file_contents:
        return prompt
    sections = [prompt.rstrip()]
    for path, content in file_contents:
        sections.append(
            f"\n\n--- FILE: {path.name} ---\n{content.rstrip()}\n--- END FILE: {path.name} ---"
        )
    return "".join(sections)


def _select_provider(
    requested: str,
    *,
    task_type: str,
    json_schema: dict[str, Any] | None,
    pools: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    if requested != "auto":
        return requested, f"explicit provider '{requested}'"

    cli_pool = pools.get("gemini_cli", {})
    api_pool = pools.get("aistudio_api", {})

    cli_ok = bool(cli_pool.get("ready") and cli_pool.get("under_cap", True))
    api_ok = bool(api_pool.get("ready") and api_pool.get("under_cap", True))
    normalized_task = (task_type or "general").strip().lower()

    prefer_cli = (normalized_task in GEMINI_CLI_PREFERRED_TASKS) and (json_schema is None)

    if prefer_cli:
        if cli_ok:
            return "gemini-cli", "auto: gemini CLI installed and under daily soft cap"
        if api_ok:
            return (
                "aistudio-api",
                "auto: gemini CLI unavailable or capped; using AI Studio API under soft cap",
            )
        return (
            "aistudio-web",
            "auto: no CLI/API quota pool ready; falling back to AI Studio Web packet",
        )

    # Structured / schema / specialized task: prefer API if ready, then CLI, then web
    if api_ok:
        return (
            "aistudio-api",
            f"auto: AI Studio API preferred for task_type='{normalized_task}'",
        )
    if cli_ok and json_schema is None:
        return (
            "gemini-cli",
            f"auto: AI Studio API unavailable; using gemini CLI for task_type='{normalized_task}'",
        )
    return (
        "aistudio-web",
        "auto: falling back to AI Studio Web packet (AI Pro / Drive / Hub)",
    )


def _extract_gemini_cli_text(stdout: str) -> tuple[str, Any]:
    stripped = stdout.strip()
    if not stripped:
        return "", None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped, None

    if isinstance(parsed, dict):
        for key in ("response", "text", "output", "result", "content"):
            val = parsed.get(key)
            if isinstance(val, str):
                return val, parsed
        # Fallback if nested under candidates
        candidates = parsed.get("candidates")
        if isinstance(candidates, list) and candidates:
            extracted = _extract_candidates_text(parsed)
            if extracted:
                return extracted, parsed
    return stripped, parsed


def _extract_candidates_text(payload: Mapping[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, Mapping):
        return ""
    content = first.get("content")
    if not isinstance(content, Mapping):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, Mapping) and isinstance(part.get("text"), str):
            chunks.append(part["text"])
    return "".join(chunks)


def _extract_gemini_api_cli_text(stdout: str) -> tuple[str, Any]:
    stripped = stdout.strip()
    if not stripped:
        return "", None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped, None

    if isinstance(parsed, dict):
        # gemini-api --stream=false -o json returns {id, status, steps, usage}
        steps = parsed.get("steps")
        if isinstance(steps, list):
            parts: list[str] = []
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                out = step.get("model_output") or step.get("output") or step.get("text")
                if isinstance(out, str):
                    parts.append(out)
                elif isinstance(out, Mapping):
                    if isinstance(out.get("text"), str):
                        parts.append(out["text"])
                    elif isinstance(out.get("parts"), list):
                        for p in out["parts"]:
                            if isinstance(p, Mapping) and isinstance(p.get("text"), str):
                                parts.append(p["text"])
            if parts:
                return "".join(parts), parsed

        for key in ("response", "text", "output"):
            if isinstance(parsed.get(key), str):
                return parsed[key], parsed

        extracted = _extract_candidates_text(parsed)
        if extracted:
            return extracted, parsed

    return stripped, parsed


def _run_gemini_cli(
    combined_prompt: str,
    *,
    model: str | None = None,
    timeout: int | None = None,
) -> dict[str, Any]:
    gemini_bin = shutil.which("gemini")
    if not gemini_bin:
        raise RuntimeError(
            "gemini CLI binary not found on PATH. Install `@google/gemini-cli` "
            "or use `--provider aistudio-web`."
        )

    effective_timeout = (
        timeout
        if timeout is not None
        else int(os.environ.get("GEMINI_OFFLOAD_TIMEOUT", str(DEFAULT_SUBPROCESS_TIMEOUT)))
    )

    stdin_payload: str | None = None
    if len(combined_prompt) <= WINDOWS_CMDLINE_SAFE_CHARS:
        cmd = [gemini_bin, "-p", combined_prompt, "--output-format", "json"]
    else:
        cmd = [
            gemini_bin,
            "-p",
            "Process the instructions and context supplied on stdin.",
            "--output-format",
            "json",
        ]
        stdin_payload = combined_prompt

    if model:
        cmd.extend(["-m", model])

    sub_env = dict(os.environ)
    sub_env.setdefault("GEMINI_CLI_TRUST_WORKSPACE", "true")

    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=sub_env,
        timeout=effective_timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:500]
        raise RuntimeError(f"gemini CLI exited with status {proc.returncode}: {detail}")

    response_text, raw = _extract_gemini_cli_text(proc.stdout)
    return {
        "response": response_text,
        "raw": raw,
        "mode": "gemini-cli",
        "command": [cmd[0], "-p", "<prompt>", "--output-format", "json"],
    }


def _run_gemini_api_cli(
    prompt: str,
    *,
    input_files: list[Path],
    model: str,
    json_schema: dict[str, Any] | None = None,
    timeout: int | None = None,
) -> dict[str, Any]:
    gemini_api_bin = shutil.which("gemini-api")
    if not gemini_api_bin:
        raise RuntimeError("gemini-api binary not found on PATH.")

    effective_timeout = (
        timeout
        if timeout is not None
        else int(os.environ.get("GEMINI_OFFLOAD_TIMEOUT", str(DEFAULT_SUBPROCESS_TIMEOUT)))
    )

    cmd = [
        gemini_api_bin,
        "generate",
        "--stdin",
        "--stream=false",
        "-o",
        "json",
        "--no-interactive",
        "-m",
        model,
    ]
    for path in input_files:
        cmd.extend(["-i", str(path)])
    if json_schema is not None:
        body_override = {
            "generation_config": {
                "response_mime_type": "application/json",
                "response_schema": json_schema,
            }
        }
        cmd.extend(["--body", json.dumps(body_override)])

    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=effective_timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:500]
        raise RuntimeError(f"gemini-api CLI exited with status {proc.returncode}: {detail}")

    response_text, raw = _extract_gemini_api_cli_text(proc.stdout)
    return {
        "response": response_text,
        "raw": raw,
        "mode": "gemini-api-cli",
        "model": model,
    }


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _post_generate_content_http(
    combined_prompt: str,
    *,
    model: str,
    api_key: str,
    json_schema: dict[str, Any] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff_sec: float = 1.0,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Pure-stdlib urllib POST to Gemini generateContent with 429/503 backoff."""
    safe_model = urllib.parse.quote(model, safe=".-_")
    url = f"{GEMINI_API_BASE}/models/{safe_model}:generateContent"

    body: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": combined_prompt}],
            }
        ]
    }
    if json_schema is not None:
        body["generationConfig"] = {
            "responseMimeType": "application/json",
            "responseSchema": json_schema,
        }

    data = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    wait_fn = sleep_fn or _sleep

    attempts = 0
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
            parsed = json.loads(raw_bytes.decode("utf-8"))
            text = _extract_candidates_text(parsed)
            return {
                "response": text,
                "raw": parsed,
                "usage_metadata": parsed.get("usageMetadata"),
                "mode": "http-stdlib",
                "model": model,
                "attempts": attempts,
            }
        except urllib.error.HTTPError as exc:
            last_error = exc
            status = exc.code
            if status in RETRYABLE_HTTP_STATUSES and attempt < max_retries:
                retry_after_hdr = None
                if exc.headers is not None:
                    retry_after_hdr = exc.headers.get("Retry-After")
                delay = base_backoff_sec * (2**attempt)
                if retry_after_hdr:
                    try:
                        parsed_delay = float(retry_after_hdr.strip())
                        if parsed_delay >= 0:
                            delay = parsed_delay
                    except ValueError:
                        pass
                exc.close()
                wait_fn(delay)
                continue
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            finally:
                exc.close()
            raise RuntimeError(
                f"Gemini API HTTP {status} for model '{model}' after {attempts} attempt(s): {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt < max_retries:
                wait_fn(base_backoff_sec * (2**attempt))
                continue
            raise RuntimeError(
                f"Gemini API network error after {attempts} attempt(s): {exc.reason}"
            ) from exc

    raise RuntimeError(f"Gemini API request failed: {last_error}")


def _extract_packet_path(packet: Mapping[str, Any]) -> Path | None:
    for key in ("path", "packet_path", "file_path", "out_path"):
        val = packet.get(key)
        if isinstance(val, Path):
            return val
        if isinstance(val, str) and val.strip():
            return Path(val)
    return None


def _run_aistudio_web(
    prompt: str,
    *,
    task_type: str,
    input_files: list[Path],
    project: str | None,
    out_path: Path | None,
    push_to_hub: bool,
    settings: Mapping[str, Any],
    home: Path,
) -> dict[str, Any]:
    proj_name = (project or "general").strip() or "general"
    proj_slug = slugify(proj_name, field_name="project")
    title = f"AI Studio Offload ({task_type})"

    target_dir: Path
    explicit_file: Path | None = None
    if out_path is not None:
        expanded = Path(out_path).expanduser()
        if expanded.suffix:
            explicit_file = expanded
            target_dir = expanded.parent
        else:
            target_dir = expanded
    else:
        target_dir = home / "offloads" / proj_slug

    target_dir.mkdir(parents=True, exist_ok=True)
    packet = prepare_aistudio_web_packet(
        project=proj_name,
        title=title,
        prompt=prompt,
        context_files=input_files or None,
        out_dir=target_dir,
        task_type=task_type,
    )

    packet_path = _extract_packet_path(packet)
    packet_content = packet.get("content") if isinstance(packet.get("content"), str) else None
    if packet_content is None and packet_path is not None and packet_path.exists():
        packet_content = packet_path.read_text(encoding="utf-8")

    if explicit_file is not None and packet_content is not None:
        explicit_file.parent.mkdir(parents=True, exist_ok=True)
        explicit_file.write_text(packet_content, encoding="utf-8")
        final_path = explicit_file
    else:
        final_path = packet_path

    hub_result: dict[str, Any] | None = None
    hub_repo = (settings.get("hub_repo") or "").strip()
    if push_to_hub and hub_repo and packet_content is not None:
        filename = final_path.name if final_path is not None else f"{proj_slug}-offload.md"
        client = GitHubHubClient(
            hub_repo,
            branch=str(settings.get("hub_branch") or "main"),
        )
        hub_result = client.push_offload_packet(
            proj_slug,
            filename,
            packet_content,
            target="ai-studio",
            dry_run=False,
        )

    instructions = packet.get("instructions") or (
        "1. Open Google AI Studio (https://aistudio.google.com/) using your Google AI Pro account.\n"
        f"2. Paste or upload the packet at: {final_path}\n"
        "3. Alternatively, upload the packet to your Google Drive handoff folder or import from GitHub Hub.\n"
        f"4. Paste the short result back into Antigravity, or save a structured plan to GitHub Hub `projects/{proj_slug}/inbox/` and run `fullstack.py pull`."
    )

    return {
        "mode": "web-pro-drive-github",
        "packet_path": str(final_path) if final_path else None,
        "out_path": str(final_path) if final_path else None,
        "packet": packet,
        "hub_upload": hub_result,
        "instructions": instructions,
    }


def offload_task(
    prompt: str,
    *,
    provider: str = "auto",
    task_type: str = "general",
    input_files: list[Path] | None = None,
    model: str | None = None,
    json_schema: dict[str, Any] | None = None,
    project: str | None = None,
    out_path: Path | None = None,
    dry_run: bool = False,
    push_to_hub: bool = False,
    settings: dict[str, Any] | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    """Secret-scan and offload a task to Gemini CLI, AI Studio API, or AI Studio Web.

    Raises ``LintError`` if any secret pattern is found in ``prompt`` or any
    file in ``input_files`` (including when ``dry_run=True``).
    """
    if provider not in VALID_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}'. Choose one of: {', '.join(sorted(VALID_PROVIDERS))}"
        )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Offload prompt must be a non-empty string.")

    # 1. Secret scan FIRST — refuse to send secrets anywhere
    resolved_inputs, file_contents = _read_and_scan_inputs(prompt, input_files)
    combined_prompt = _compose_prompt_with_files(prompt, file_contents)

    # 2. Load config & detect pools
    fullstack_home = home if home is not None else get_fullstack_home()
    cfg = (
        load_settings(path=fullstack_home / "settings.json" if home is not None else None)
        if settings is None
        else dict(settings)
    )
    pools = detect_available_pools(cfg, home=fullstack_home)

    selected_provider, selection_reason = _select_provider(
        provider,
        task_type=task_type,
        json_schema=json_schema,
        pools=pools,
    )

    resolved_model = (
        model
        or os.environ.get("GEMINI_OFFLOAD_MODEL", "").strip()
        or (
            DEFAULT_AISTUDIO_API_MODEL
            if selected_provider == "aistudio-api"
            else None
        )
    )

    # 3. Dry run preview (zero network / subprocess / disk writes)
    if dry_run:
        if selected_provider == "gemini-cli":
            preview_action = f"subprocess: gemini -p <{len(combined_prompt)} chars> --output-format json"
        elif selected_provider == "aistudio-api":
            api_mode = pools["aistudio_api"]["mode"]
            if api_mode == "gemini-api-cli":
                preview_action = f"subprocess: gemini-api generate -m {resolved_model} --stream=false -o json"
            else:
                preview_action = (
                    f"HTTP POST {GEMINI_API_BASE}/models/{resolved_model}:generateContent"
                )
        else:
            proj_slug = slugify((project or "general").strip() or "general", field_name="project")
            preview_action = (
                f"prepare AI Studio Web Markdown packet for project '{proj_slug}'"
                + (" + upload to GitHub Hub" if push_to_hub and cfg.get("hub_repo") else "")
            )

        return {
            "status": "dry_run",
            "dry_run": True,
            "requested_provider": provider,
            "provider": selected_provider,
            "selection_reason": selection_reason,
            "task_type": task_type,
            "model": resolved_model,
            "project": project,
            "input_files": [str(p) for p in resolved_inputs],
            "prompt_chars": len(prompt),
            "combined_chars": len(combined_prompt),
            "secrets_checked": True,
            "push_to_hub": push_to_hub,
            "preview_action": preview_action,
        }

    # 4. Execute selected provider
    fallback_note: str | None = None
    if selected_provider == "gemini-cli":
        try:
            cli_res = _run_gemini_cli(combined_prompt, model=model)
        except RuntimeError as exc:
            err_lower = str(exc).lower()
            if provider == "auto" and (
                "no longer supported" in err_lower or "migrate to the antigravity" in err_lower
            ):
                fallback_note = (
                    "gemini-cli individual Google-account auth was migrated to Antigravity; "
                    "auto-fell back to the next ready pool."
                )
                if pools["aistudio_api"]["ready"] and pools["aistudio_api"]["under_cap"]:
                    selected_provider = "aistudio-api"
                    selection_reason = fallback_note
                else:
                    selected_provider = "aistudio-web"
                    selection_reason = fallback_note
            else:
                raise
        else:
            if out_path is not None:
                dest = Path(out_path).expanduser()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(cli_res["response"], encoding="utf-8")
            quota = record_quota_event(
                "gemini_cli",
                f"offload:{task_type}",
                {
                    "project": project,
                    "model": model,
                    "chars": len(cli_res["response"]),
                },
                home=fullstack_home,
            )
            return {
                "status": "ok",
                "dry_run": False,
                "requested_provider": provider,
                "provider": "gemini-cli",
                "selection_reason": selection_reason,
                "task_type": task_type,
                "model": model,
                "project": project,
                "response": cli_res["response"],
                "raw": cli_res["raw"],
                "out_path": str(Path(out_path).expanduser()) if out_path else None,
                "quota": quota,
            }

    if selected_provider == "aistudio-api":
        api_model = resolved_model or DEFAULT_AISTUDIO_API_MODEL
        if shutil.which("gemini-api"):
            api_res = _run_gemini_api_cli(
                prompt,
                input_files=resolved_inputs,
                model=api_model,
                json_schema=json_schema,
            )
        else:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set and `gemini-api` binary is not installed. "
                    "Set GEMINI_API_KEY or use `--provider aistudio-web`."
                )
            api_res = _post_generate_content_http(
                combined_prompt,
                model=api_model,
                api_key=api_key,
                json_schema=json_schema,
            )

        if out_path is not None:
            dest = Path(out_path).expanduser()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(api_res["response"], encoding="utf-8")

        quota = record_quota_event(
            "aistudio_api",
            f"offload:{task_type}",
            {
                "project": project,
                "model": api_model,
                "mode": api_res.get("mode"),
                "chars": len(api_res["response"]),
            },
            home=fullstack_home,
        )
        return {
            "status": "ok",
            "dry_run": False,
            "requested_provider": provider,
            "provider": "aistudio-api",
            "mode": api_res.get("mode"),
            "selection_reason": selection_reason,
            "task_type": task_type,
            "model": api_model,
            "project": project,
            "response": api_res["response"],
            "raw": api_res.get("raw"),
            "usage_metadata": api_res.get("usage_metadata"),
            "out_path": str(Path(out_path).expanduser()) if out_path else None,
            "quota": quota,
        }

    # selected_provider == "aistudio-web"
    web_res = _run_aistudio_web(
        prompt,
        task_type=task_type,
        input_files=resolved_inputs,
        project=project,
        out_path=out_path,
        push_to_hub=push_to_hub,
        settings=cfg,
        home=fullstack_home,
    )
    quota = record_quota_event(
        "aistudio_web",
        f"offload:{task_type}",
        {
            "project": project,
            "packet_path": web_res.get("packet_path"),
            "pushed_to_hub": bool(web_res.get("hub_upload")),
        },
        home=fullstack_home,
    )
    return {
        "status": "ok",
        "dry_run": False,
        "requested_provider": provider,
        "provider": "aistudio-web",
        "mode": web_res["mode"],
        "selection_reason": selection_reason,
        "task_type": task_type,
        "project": project,
        "packet_path": web_res["packet_path"],
        "out_path": web_res["out_path"],
        "instructions": web_res["instructions"],
        "hub_upload": web_res["hub_upload"],
        "quota": quota,
    }
