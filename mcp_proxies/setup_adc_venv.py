#!/usr/bin/env python3
"""Setup helper for the optional GCP ADC MCP proxy venv and mcp_config.json.

Pure Python >=3.10 standard library ONLY.

What this script does:
1. Checks that ``gcloud`` is installed and the GCP Application Default
   Credentials (ADC) file exists (Windows ``%APPDATA%\\gcloud\\...`` or POSIX
   ``~/.config/gcloud/...`` or ``GOOGLE_APPLICATION_CREDENTIALS``).
2. Creates an isolated Python virtual environment at
   ``~/.gemini/fullstack/mcp_venv`` (honoring ``GEMINI_FULLSTACK_HOME``).
3. Installs ``google-auth`` and ``httpx`` into that isolated venv (leaving the
   user's global Python untouched).
4. Renders ``mcp_config.json`` in the plugin directory from
   ``mcp_config.template.json`` (or a built-in default template if none exists),
   wiring the venv Python executable and ``mcp_proxies/adc_mcp_proxy.py``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Mapping
import venv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp_proxies.adc_mcp_proxy import DEFAULT_MCP_ENDPOINT, resolve_adc_file_path

REQUIRED_PACKAGES: tuple[str, ...] = ("google-auth", "httpx")
COLAB_MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"


def get_default_venv_dir(env: Mapping[str, str] | None = None) -> Path:
    env_map = os.environ if env is None else env
    override = env_map.get("GEMINI_FULLSTACK_HOME", "").strip()
    base = Path(override).expanduser() if override else (Path.home() / ".gemini" / "fullstack")
    return base / "mcp_venv"


def venv_python_path(venv_dir: Path, *, platform: str | None = None) -> Path:
    plat = sys.platform if platform is None else platform
    if plat.startswith("win"):
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _substitute_placeholders(obj: Any, replacements: dict[str, str]) -> Any:
    """Recursively replace placeholder strings in a parsed JSON structure.

    Doing substitution after ``json.loads`` guarantees Windows backslashes in
    paths are safely JSON-escaped when serialized back out.
    """
    if isinstance(obj, str):
        result = obj
        for token, value in replacements.items():
            if token in result:
                result = result.replace(token, value)
        return result
    if isinstance(obj, list):
        return [_substitute_placeholders(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, replacements) for k, v in obj.items()}
    return obj


def _default_mcp_template() -> dict[str, Any]:
    return {
        "mcpServers": {
            "gemini-notebook-adc": {
                "command": "{{VENV_PYTHON}}",
                "args": ["{{PROXY_SCRIPT}}"],
                "env": {
                    "MCP_PROXY_ENDPOINT": DEFAULT_MCP_ENDPOINT,
                    "MCP_PROXY_SCOPES": "https://www.googleapis.com/auth/cloud-platform",
                    "MCP_PROXY_GCP_PROJECT": "{{GCP_PROJECT}}",
                },
            },
            "colab-adc": {
                "command": "{{VENV_PYTHON}}",
                "args": ["{{PROXY_SCRIPT}}"],
                "env": {
                    "MCP_PROXY_ENDPOINT": COLAB_MCP_ENDPOINT,
                    "MCP_PROXY_SCOPES": "https://www.googleapis.com/auth/cloud-platform",
                    "MCP_PROXY_GCP_PROJECT": "{{GCP_PROJECT}}",
                },
            },
        }
    }


def render_mcp_config(
    *,
    plugin_dir: Path,
    venv_python: Path,
    proxy_script: Path,
    template_path: Path | None = None,
    gcp_project: str | None = None,
) -> dict[str, Any]:
    """Render ``mcp_config.json`` structure from template or built-in default."""
    tpl_path = template_path or (plugin_dir / "mcp_config.template.json")
    if tpl_path.exists():
        raw_template = json.loads(tpl_path.read_text(encoding="utf-8"))
    else:
        raw_template = _default_mcp_template()

    project_val = (gcp_project or "").strip()
    replacements = {
        "{{VENV_PYTHON}}": str(venv_python),
        "${VENV_PYTHON}": str(venv_python),
        "__VENV_PYTHON__": str(venv_python),
        "{{PROXY_SCRIPT}}": str(proxy_script),
        "${PROXY_SCRIPT}": str(proxy_script),
        "__PROXY_SCRIPT__": str(proxy_script),
        "{{PLUGIN_ROOT}}": str(plugin_dir),
        "${PLUGIN_ROOT}": str(plugin_dir),
        "__PLUGIN_ROOT__": str(plugin_dir),
        "${PLUGIN_DIR}": str(plugin_dir),
        "{{GCP_PROJECT}}": project_val,
        "${GCP_PROJECT}": project_val,
        "__GCP_PROJECT__": project_val,
    }

    rendered = _substitute_placeholders(raw_template, replacements)

    # Normalize any server entries referencing adc_mcp_proxy.py so relative
    # paths or generic "python" commands are resolved to the isolated venv.
    servers = rendered.get("mcpServers")
    if isinstance(servers, dict):
        for server_cfg in servers.values():
            if not isinstance(server_cfg, dict):
                continue
            args = server_cfg.get("args")
            if isinstance(args, list) and any(
                isinstance(a, str) and "adc_mcp_proxy.py" in a for a in args
            ):
                cmd = server_cfg.get("command")
                if not cmd or cmd in {"python", "python3", "py"}:
                    server_cfg["command"] = str(venv_python)
                normalized_args: list[Any] = []
                for arg in args:
                    if isinstance(arg, str) and arg.replace("\\", "/").endswith(
                        "mcp_proxies/adc_mcp_proxy.py"
                    ):
                        normalized_args.append(str(proxy_script))
                    else:
                        normalized_args.append(arg)
                server_cfg["args"] = normalized_args

                env_block = server_cfg.get("env")
                if isinstance(env_block, dict):
                    if project_val:
                        env_block["MCP_PROXY_GCP_PROJECT"] = project_val
                    elif env_block.get("MCP_PROXY_GCP_PROJECT") == "":
                        env_block.pop("MCP_PROXY_GCP_PROJECT", None)

    return rendered


def check_adc_prerequisites(
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Inspect ``gcloud`` binary and GCP ADC file availability."""
    gcloud_bin = which_fn("gcloud")
    adc_file = resolve_adc_file_path(env=env)
    adc_exists = adc_file.exists()

    missing: list[str] = []
    next_steps: list[str] = []
    if not gcloud_bin:
        missing.append("gcloud CLI")
        next_steps.append(
            "Install Google Cloud CLI (gcloud): https://cloud.google.com/sdk/docs/install"
        )
    if not adc_exists:
        missing.append("GCP ADC credentials file")
        next_steps.append(
            "Authenticate Application Default Credentials: "
            "gcloud auth application-default login"
        )

    return {
        "gcloud_binary": gcloud_bin,
        "gcloud_installed": bool(gcloud_bin),
        "adc_file": str(adc_file),
        "adc_exists": adc_exists,
        "prerequisites_met": bool(gcloud_bin and adc_exists),
        "missing": missing,
        "next_steps": next_steps,
    }


def setup_adc_mcp(
    *,
    plugin_dir: Path | None = None,
    venv_dir: Path | None = None,
    gcp_project: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_install: bool = False,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Create the isolated ADC MCP venv and write ``mcp_config.json``."""
    resolved_plugin_dir = (plugin_dir or REPO_ROOT).resolve()
    resolved_venv_dir = (venv_dir or get_default_venv_dir(env=env)).resolve()
    resolved_venv_python = venv_python_path(resolved_venv_dir)
    proxy_script = resolved_plugin_dir / "mcp_proxies" / "adc_mcp_proxy.py"
    template_path = resolved_plugin_dir / "mcp_config.template.json"
    output_config_path = resolved_plugin_dir / "mcp_config.json"

    prereqs = check_adc_prerequisites(env=env, which_fn=which_fn)
    rendered_config = render_mcp_config(
        plugin_dir=resolved_plugin_dir,
        venv_python=resolved_venv_python,
        proxy_script=proxy_script,
        template_path=template_path,
        gcp_project=gcp_project,
    )
    pip_command = [
        str(resolved_venv_python),
        "-m",
        "pip",
        "install",
        "--upgrade",
        *REQUIRED_PACKAGES,
    ]

    result: dict[str, Any] = {
        "status": "dry_run" if dry_run else "ok",
        "dry_run": dry_run,
        "prerequisites": prereqs,
        "plugin_dir": str(resolved_plugin_dir),
        "venv_dir": str(resolved_venv_dir),
        "venv_python": str(resolved_venv_python),
        "proxy_script": str(proxy_script),
        "template_used": str(template_path) if template_path.exists() else None,
        "mcp_config_path": str(output_config_path),
        "pip_command": pip_command,
        "packages": list(REQUIRED_PACKAGES),
        "config_preview": rendered_config,
        "venv_created": False,
        "packages_installed": False,
        "config_written": False,
    }

    if dry_run:
        return result

    if not prereqs["adc_exists"] and not force:
        result["status"] = "blocked"
        result["error"] = (
            "GCP ADC credentials file not found. Run "
            "`gcloud auth application-default login` first, or pass --force "
            "to create the venv and mcp_config.json anyway."
        )
        return result

    if not resolved_venv_python.exists():
        resolved_venv_dir.parent.mkdir(parents=True, exist_ok=True)
        builder = venv.EnvBuilder(with_pip=True)
        builder.create(str(resolved_venv_dir))
        result["venv_created"] = True

    if not skip_install:
        proc = run_fn(
            pip_command,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            result["status"] = "error"
            result["error"] = (
                f"Failed to install MCP proxy dependencies ({', '.join(REQUIRED_PACKAGES)}): "
                f"{(proc.stderr or proc.stdout or '').strip()[:500]}"
            )
            return result
        result["packages_installed"] = True

    output_config_path.parent.mkdir(parents=True, exist_ok=True)
    output_config_path.write_text(
        json.dumps(rendered_config, indent=2) + "\n",
        encoding="utf-8",
    )
    result["config_written"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Set up isolated GCP ADC MCP venv and activate mcp_config.json."
    )
    parser.add_argument(
        "--plugin-dir",
        type=Path,
        default=None,
        help="Plugin directory containing mcp_proxies/ and mcp_config.template.json.",
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=None,
        help="Target venv directory (default: ~/.gemini/fullstack/mcp_venv).",
    )
    parser.add_argument(
        "--gcp-project",
        default=None,
        help="Optional GCP quota project ID written to MCP_PROXY_GCP_PROJECT.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check prerequisites and preview venv/config actions without making changes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Proceed with venv and mcp_config.json creation even if ADC file is missing.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip install step (useful if packages are already installed).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit JSON output.",
    )
    args = parser.parse_args(argv)

    outcome = setup_adc_mcp(
        plugin_dir=args.plugin_dir,
        venv_dir=args.venv_dir,
        gcp_project=args.gcp_project,
        dry_run=args.dry_run,
        force=args.force,
        skip_install=args.skip_install,
    )

    if args.as_json:
        print(json.dumps(outcome, indent=2))
    else:
        prereqs = outcome["prerequisites"]
        print(f"ADC MCP Setup [{outcome['status'].upper()}]")
        print(f"  gcloud CLI : {'found (' + prereqs['gcloud_binary'] + ')' if prereqs['gcloud_installed'] else 'MISSING'}")
        print(f"  ADC file   : {prereqs['adc_file']} ({'found' if prereqs['adc_exists'] else 'MISSING'})")
        print(f"  Venv dir   : {outcome['venv_dir']}")
        print(f"  MCP config : {outcome['mcp_config_path']}")
        if outcome.get("error"):
            print(f"  Error      : {outcome['error']}")
        if prereqs.get("next_steps"):
            print("  Next steps :")
            for step in prereqs["next_steps"]:
                print(f"    - {step}")

    return 0 if outcome["status"] in {"ok", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
