"""Comprehensive end-to-end tests for gemini-fullstack Antigravity lifecycle hooks.

Every hook script is executed via subprocess (matching Antigravity's actual
stdin/stdout JSON execution contract) inside an isolated temporary
GEMINI_FULLSTACK_HOME so tests never touch user state. All synthetic secret
strings are constructed via concatenation so secret scanners never flag tests.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
HOOKS_JSON_PATH = PLUGIN_ROOT / "hooks.json"

HOOK_SCRIPTS = (
    "hooks/session_start.py",
    "hooks/pre_invocation_router.py",
    "hooks/pre_tool_guard.py",
    "hooks/post_tool_runcard.py",
    "hooks/stop_checkpoint.py",
)

# Synthetic secret fixtures built via concatenation (never literal secrets).
SYNTHETIC_SECRETS: tuple[tuple[str, str], ...] = (
    ("google_api_key", "AIza" + "SyB9xK2mQ7vL4nP8rT1wZ6cF3jH5dG0aE8u"),
    ("github_pat", "ghp_" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"),
    ("github_oauth", "gho_" + "ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210"),
    ("github_fine_grained", "github_pat_" + "11ABCDEFG_0123456789abcdefghijKLMN"),
    ("sk_key", "sk-" + "proj-AbCdEf1234567890GhIjKlMnOpQrStUv"),
    ("hf_token", "hf_" + "aBcDeFgHiJkLmNoPqRsTuVwXyZ123456"),
    ("aws_key", "AKIA" + "IOSFODNN7EXAMPLE"),
    ("google_oauth_secret", "GOCSPX-" + "AbCdEfGh1234567890IjKlMn"),
    ("pem_key", "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEowIBAAKCAQEA"),
    ("inline_api_key", "GEMINI_API" + "_KEY=live_val_9876543210abcdef"),
    ("inline_secret", "CLIENT_" + "SECRET=prod_token_445566778899"),
    ("inline_password", "DB_" + "PASSWORD=MySuperSecretPass99!"),
)


def _run_hook_subprocess(
    rel_script: str,
    payload: dict[str, Any] | str,
    *,
    env_overrides: dict[str, str | None] | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any], float]:
    """Execute a hook script via subprocess and parse its JSON stdout."""
    env = os.environ.copy()
    if env_overrides:
        for key, val in env_overrides.items():
            if val is None:
                env.pop(key, None)
            else:
                env[key] = val

    stdin_text = payload if isinstance(payload, str) else json.dumps(payload)
    script_path = PLUGIN_ROOT / rel_script

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=str(PLUGIN_ROOT),
        env=env,
        timeout=5,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    parsed = json.loads(proc.stdout.strip()) if proc.stdout.strip() else {}
    return proc, parsed, elapsed


class TestHooksManifestSchema(unittest.TestCase):
    """Validate hooks.json structure against Antigravity hooks.md contract."""

    def test_hooks_json_exists_and_valid_schema(self) -> None:
        self.assertTrue(HOOKS_JSON_PATH.is_file(), "hooks.json must live at plugin root")
        data = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)

        expected_hooks = {
            "session-context-loader": ("SessionStart", False, None, "python hooks/session_start.py"),
            "quota-and-gpu-router": ("PreInvocation", False, None, "python hooks/pre_invocation_router.py"),
            "secret-and-hygiene-guard": (
                "PreToolUse",
                True,
                "write_file|edit_file",
                "python hooks/pre_tool_guard.py",
            ),
            "gpu-runcard-capture": ("PostToolUse", True, "run_command", "python hooks/post_tool_runcard.py"),
            "closed-loop-checkpoint": ("Stop", False, None, "python hooks/stop_checkpoint.py"),
        }

        self.assertEqual(set(data.keys()), set(expected_hooks.keys()))

        for hook_name, (event_name, grouped, expected_matcher, expected_cmd) in expected_hooks.items():
            spec = data[hook_name]
            self.assertIn(event_name, spec)
            entries = spec[event_name]
            self.assertIsInstance(entries, list)
            self.assertEqual(len(entries), 1)

            if grouped:
                group = entries[0]
                self.assertEqual(group.get("matcher"), expected_matcher)
                handlers = group.get("hooks")
                self.assertIsInstance(handlers, list)
                self.assertEqual(len(handlers), 1)
                handler = handlers[0]
            else:
                handler = entries[0]
                self.assertNotIn("matcher", handler)

            self.assertEqual(handler.get("type"), "command")
            self.assertEqual(handler.get("command"), expected_cmd)
            self.assertEqual(handler.get("timeout"), 5)

            script_rel = expected_cmd.split(" ", 1)[1]
            self.assertTrue((PLUGIN_ROOT / script_rel).is_file(), f"Missing {script_rel}")

    def test_all_hook_modules_use_pure_stdlib_only(self) -> None:
        allowed = set(sys.stdlib_module_names) | {"common", "hooks"}
        py_files = [PLUGIN_ROOT / "hooks" / "common.py"] + [PLUGIN_ROOT / s for s in HOOK_SCRIPTS]
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertIn(top, allowed, f"{py_file.name} imports non-stdlib module {top}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    if node.module:
                        top = node.module.split(".", 1)[0]
                        self.assertIn(top, allowed, f"{py_file.name} imports non-stdlib module {top}")

    def test_all_hooks_fail_open_and_run_via_hooks_json_command(self) -> None:
        data = json.loads(HOOKS_JSON_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "GEMINI_FULLSTACK_HOME": str(Path(tmp) / "fs_home"),
                "COLAB_GPU_BRIDGE_CONFIG": str(Path(tmp) / "missing.json"),
            }
            for script in HOOK_SCRIPTS:
                for raw_input in ("", "{malformed", "[]"):
                    with self.subTest(script=script, raw_input=raw_input):
                        proc, out, elapsed = _run_hook_subprocess(script, raw_input, env_overrides=env)
                        self.assertEqual(proc.returncode, 0)
                        self.assertIsInstance(out, dict)
                        self.assertLess(elapsed, 1.0)

            # Execute literal commands from hooks.json with cwd=PLUGIN_ROOT via shell
            full_env = os.environ.copy()
            full_env.update(env)
            for hook_name, spec in data.items():
                event_list = next(v for k, v in spec.items() if k != "enabled")
                first = event_list[0]
                handler = first["hooks"][0] if "hooks" in first else first
                cmd = handler["command"]
                with self.subTest(hook_name=hook_name, cmd=cmd):
                    proc = subprocess.run(
                        cmd,
                        input="{}",
                        capture_output=True,
                        text=True,
                        cwd=str(PLUGIN_ROOT),
                        env=full_env,
                        shell=True,
                        timeout=5,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    parsed = json.loads(proc.stdout.strip())
                    self.assertIsInstance(parsed, dict)


class TestSessionStartHook(unittest.TestCase):
    """Test session-context-loader (SessionStart)."""

    def test_registered_project_status_summary_and_git_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fs_home = root / "fullstack_home"
            repo_dir = root / "my-repo"
            handoff_dir = fs_home / "handoffs" / "my-app"
            pending_dir = fs_home / "pending_runcards"
            colab_cfg = root / "colab_gpu_bridge.json"

            (repo_dir / ".git" / "refs" / "heads").mkdir(parents=True)
            (repo_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (repo_dir / ".git" / "refs" / "heads" / "main").write_text(
                "1111111111111111111111111111111111111111\n", encoding="utf-8"
            )

            handoff_dir.mkdir(parents=True)
            (handoff_dir / "plan-1.md").write_text("---\nstatus: approved\n---\n# Plan 1\n", encoding="utf-8")
            (handoff_dir / "plan-2.md").write_text("---\nstatus: approved\n---\n# Plan 2\n", encoding="utf-8")
            (handoff_dir / "plan-draft.md").write_text("---\nstatus: draft\n---\n# Draft\n", encoding="utf-8")
            (handoff_dir / "old").mkdir()
            (handoff_dir / "old" / "archived.md").write_text(
                "---\nstatus: approved\n---\n# Archived\n", encoding="utf-8"
            )

            pending_dir.mkdir(parents=True)
            (pending_dir / "run-01.json").write_text('{"run_id":"run-01"}\n', encoding="utf-8")
            colab_cfg.write_text('{"notebook_url": "https://colab.research.google.com/"}\n', encoding="utf-8")

            fs_home.mkdir(parents=True, exist_ok=True)
            (fs_home / "settings.json").write_text(
                json.dumps({"hub_repo": "example-org/hub", "stop_hook_mode": "auto"}),
                encoding="utf-8",
            )
            (fs_home / "projects.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "projects": {
                            "my-app": {
                                "project": "My App",
                                "slug": "my-app",
                                "tag": "v2",
                                "repo": str(repo_dir),
                                "handoff_dir": str(handoff_dir),
                                "hub_repo": "example-org/hub",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            payload = {
                "conversationId": "conv-session-001",
                "cwd": str(repo_dir),
                "workspacePaths": [str(repo_dir)],
                "hookEventName": "SessionStart",
            }
            proc, out, elapsed = _run_hook_subprocess(
                "hooks/session_start.py",
                payload,
                env_overrides={
                    "GEMINI_FULLSTACK_HOME": str(fs_home),
                    "COLAB_GPU_BRIDGE_CONFIG": str(colab_cfg),
                    "GEMINI_API_KEY": "synthetic_" + "unit_test_key_value",
                },
            )
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 1.0)
            self.assertIn("injectSteps", out)
            msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("My App", msg)
            self.assertIn("tag=v2", msg)
            self.assertIn("hub=example-org/hub", msg)
            self.assertIn("Approved plans: 2", msg)
            self.assertIn("Pending Run Cards: 1", msg)
            self.assertIn("colab-gpu=configured", msg)
            self.assertIn("GEMINI_API_KEY=set", msg)
            self.assertIn("stop_hook_mode=auto", msg)
            self.assertLessEqual(len(msg.splitlines()), 4)

            state_file = fs_home / "state" / "conv-session-001.json"
            self.assertTrue(state_file.is_file())
            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(state["initial_git_sha"], "1111111111111111111111111111111111111111")

    def test_unregistered_and_ecosystem_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fs_home = root / "fullstack_home"
            repo_dir = root / "eco-repo"
            repo_dir.mkdir(parents=True)
            (repo_dir / ".ecosystem.json").write_text(
                json.dumps({"project": "Local Eco", "slug": "local-eco", "tag": "alpha"}),
                encoding="utf-8",
            )
            missing_colab = root / "does_not_exist.json"

            proc, out, elapsed = _run_hook_subprocess(
                "hooks/session_start.py",
                {"conversationId": "conv-eco", "cwd": str(repo_dir), "workspacePaths": [str(repo_dir)]},
                env_overrides={
                    "GEMINI_FULLSTACK_HOME": str(fs_home),
                    "COLAB_GPU_BRIDGE_CONFIG": str(missing_colab),
                    "GEMINI_API_KEY": None,
                },
            )
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 1.0)
            msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("Local Eco", msg)
            self.assertIn("colab-gpu=unconfigured", msg)
            self.assertIn("GEMINI_API_KEY=unset", msg)
            self.assertIn("stop_hook_mode=advisory", msg)


class TestPreInvocationRouterHook(unittest.TestCase):
    """Test quota-and-gpu-router (PreInvocation)."""

    def test_routes_all_four_intents_on_first_invocation(self) -> None:
        cases = (
            ("Please run a Blender Cycles 3D render on Colab GPU", "colab-gpu-bridge"),
            ("Fine-tune a LoRA with PyTorch on CUDA", "colab_bridge.py"),
            ("Prepare an Audio Overview and research detour for NotebookLM", "notebook-research"),
            ("Offload this YouTube video to AI Studio and transcribe it", "ai-studio-offload"),
            ("Pull plan from Gemini Web and sync hub then push snapshot", "hub-sync"),
        )
        for prompt, expected_snippet in cases:
            with self.subTest(prompt=prompt):
                proc, out, elapsed = _run_hook_subprocess(
                    "hooks/pre_invocation_router.py",
                    {
                        "invocationNum": 1,
                        "lastUserInput": prompt,
                        "hookEventName": "PreInvocation",
                    },
                )
                self.assertEqual(proc.returncode, 0)
                self.assertLess(elapsed, 1.0)
                self.assertIn("injectSteps", out)
                msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
                self.assertIn(expected_snippet, msg)

    def test_dedup_suppresses_invocation_gt_1_and_non_matching_prompts(self) -> None:
        for inv_num in (2, 3, 10, 0, None, True):
            with self.subTest(invocationNum=inv_num):
                payload: dict[str, Any] = {
                    "lastUserInput": "Run Blender Cycles on Colab GPU and send to NotebookLM",
                    "hookEventName": "PreInvocation",
                }
                if inv_num is not None:
                    payload["invocationNum"] = inv_num
                proc, out, elapsed = _run_hook_subprocess("hooks/pre_invocation_router.py", payload)
                self.assertEqual(proc.returncode, 0)
                self.assertLess(elapsed, 1.0)
                self.assertEqual(out, {})

        # Non-matching prompt on invocationNum == 1 returns {}
        proc, out, elapsed = _run_hook_subprocess(
            "hooks/pre_invocation_router.py",
            {"invocationNum": 1, "lastUserInput": "Fix the unit test assertion in parser.py"},
        )
        self.assertEqual(proc.returncode, 0)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(out, {})


class TestPreToolGuardHook(unittest.TestCase):
    """Test secret-and-hygiene-guard (PreToolUse)."""

    def test_blocks_all_secret_patterns_on_protected_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs_home = Path(tmp) / "fullstack_home"
            protected_paths = (
                str(fs_home / "settings.json"),
                str(Path(tmp) / "repo" / "handoffs" / "plan.md"),
                str(Path(tmp) / "repo" / "offloads" / "packet.md"),
                str(Path(tmp) / "AGY-Handoff" / "plan.md"),
                str(Path(tmp) / "repo" / "snapshot.md"),
                str(Path(tmp) / "repo" / "run1-runcard.json"),
                str(Path(tmp) / "repo" / ".ecosystem.json"),
            )

            for idx, (kind, token) in enumerate(SYNTHETIC_SECRETS):
                target = protected_paths[idx % len(protected_paths)]
                with self.subTest(kind=kind, target=target):
                    payload = {
                        "hookEventName": "PreToolUse",
                        "toolCall": {
                            "id": f"tool_{idx}",
                            "name": "write_file",
                            "args": {
                                "Path": target,
                                "Content": f"config note: {token}\n",
                            },
                        },
                    }
                    proc, out, elapsed = _run_hook_subprocess(
                        "hooks/pre_tool_guard.py",
                        payload,
                        env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
                    )
                    self.assertEqual(proc.returncode, 0)
                    self.assertLess(elapsed, 1.0)
                    self.assertEqual(out.get("decision"), "deny")
                    reason = out.get("reason", "")
                    self.assertIn("secret-and-hygiene-guard", reason)
                    # Ensure raw token is never leaked back in reason.
                    self.assertNotIn(token, reason)

    def test_blocks_edit_file_edits_list_and_fullstack_cli_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs_home = Path(tmp) / "fullstack_home"
            secret = "ghp_" + "9876543210abcdefghijklmnopqrstuvwxyz"

            # edit_file with Edits array
            proc, out, _ = _run_hook_subprocess(
                "hooks/pre_tool_guard.py",
                {
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(Path(tmp) / "docs" / "snapshot.md"),
                            "Edits": [
                                {"Target": "old", "Replacement": "clean line"},
                                {"Target": "tok", "Replacement": f"token: {secret}"},
                            ],
                        },
                    }
                },
                env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out.get("decision"), "deny")

            # run_command with fullstack.py push-snapshot / log-run / offload
            for subcmd in ("push-snapshot", "log-run", "offload"):
                with self.subTest(subcmd=subcmd):
                    proc, out, _ = _run_hook_subprocess(
                        "hooks/pre_tool_guard.py",
                        {
                            "toolCall": {
                                "name": "run_command",
                                "args": {
                                    "CommandLine": f'python fullstack.py {subcmd} --note "{secret}"'
                                },
                            }
                        },
                        env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
                    )
                    self.assertEqual(proc.returncode, 0)
                    self.assertEqual(out.get("decision"), "deny")

    def test_allows_clean_writes_placeholders_normal_files_and_fails_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs_home = Path(tmp) / "fullstack_home"

            # Clean protected write with env placeholder
            proc, out, _ = _run_hook_subprocess(
                "hooks/pre_tool_guard.py",
                {
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(Path(tmp) / "snapshot.md"),
                            "Content": "Set GEMINI_API_KEY=${GEMINI_API_KEY} and PASSWORD=<your-password>\n",
                        },
                    }
                },
                env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {"decision": "allow"})

            # Unrelated file write does not get blocked
            proc, out, _ = _run_hook_subprocess(
                "hooks/pre_tool_guard.py",
                {
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(Path(tmp) / "src" / "main.py"),
                            "Content": "print('hello')\n",
                        },
                    }
                },
                env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {"decision": "allow"})

            # Clean run_command returns explicit allow decision
            proc, out, _ = _run_hook_subprocess(
                "hooks/pre_tool_guard.py",
                {
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "python fullstack.py push-snapshot --project demo"},
                    }
                },
                env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {"decision": "allow"})

            # Malformed stdin JSON fails open with explicit allow decision (never empty {} deny)
            proc, out, _ = _run_hook_subprocess(
                "hooks/pre_tool_guard.py",
                "{invalid-json",
                env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {"decision": "allow"})


class TestPostToolRuncardHook(unittest.TestCase):
    """Test gpu-runcard-capture (PostToolUse)."""

    def test_ignores_unrelated_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs_home = Path(tmp) / "fullstack_home"
            proc, out, elapsed = _run_hook_subprocess(
                "hooks/post_tool_runcard.py",
                {
                    "conversationId": "conv-post-1",
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}},
                },
                env_overrides={"GEMINI_FULLSTACK_HOME": str(fs_home)},
            )
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 1.0)
            self.assertEqual(out, {})
            self.assertFalse((fs_home / "telemetry.jsonl").exists())
            self.assertFalse((fs_home / "state" / "conv-post-1.json").exists())

    def test_captures_colab_offload_and_detour_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs_home = Path(tmp) / "fullstack_home"
            env = {"GEMINI_FULLSTACK_HOME": str(fs_home)}

            commands = (
                ("python colab_bridge.py blender scene.py --log-to-hub", ""),
                ("python fullstack.py offload --prompt summarize", ""),
                ("python fullstack.py detour --project demo --title lit", "exit status 1"),
            )
            for cmd, err in commands:
                payload: dict[str, Any] = {
                    "conversationId": "conv-post-2",
                    "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                }
                if err:
                    payload["error"] = err
                proc, out, elapsed = _run_hook_subprocess(
                    "hooks/post_tool_runcard.py", payload, env_overrides=env
                )
                self.assertEqual(proc.returncode, 0)
                self.assertLess(elapsed, 1.0)
                self.assertEqual(out, {})  # Never overwrites tool output

            state = json.loads((fs_home / "state" / "conv-post-2.json").read_text(encoding="utf-8"))
            self.assertEqual(state["colab_jobs"], 1)
            self.assertEqual(state["offloads"], 2)
            self.assertFalse(state["last_ok"])

            lines = (fs_home / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            events = [json.loads(line) for line in lines]
            self.assertEqual(events[0]["kind"], "colab_job")
            self.assertEqual(events[0]["subcommand"], "blender")
            self.assertTrue(events[0]["ok"])
            self.assertEqual(events[1]["kind"], "offload")
            self.assertTrue(events[1]["ok"])
            self.assertEqual(events[2]["kind"], "detour")
            self.assertFalse(events[2]["ok"])
            self.assertIn("exit status 1", events[2]["error"])


class TestStopCheckpointHook(unittest.TestCase):
    """Test closed-loop-checkpoint (Stop)."""

    def test_advisory_vs_auto_mode_and_loop_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs_home = Path(tmp) / "fullstack_home"
            env = {"GEMINI_FULLSTACK_HOME": str(fs_home)}

            # Seed activity via PostToolUse hook first
            _run_hook_subprocess(
                "hooks/post_tool_runcard.py",
                {
                    "conversationId": "conv-stop-1",
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "python colab_bridge.py ml train.py"},
                    },
                },
                env_overrides=env,
            )

            # 1. Default advisory mode: allows stop cleanly and logs advisory telemetry
            proc, out, elapsed = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-stop-1",
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 1.0)
            self.assertEqual(out, {})

            telemetry = [
                json.loads(line)
                for line in (fs_home / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
            ]
            self.assertEqual(telemetry[-1]["event"], "stop_checkpoint")
            self.assertEqual(telemetry[-1]["mode"], "advisory")
            self.assertEqual(telemetry[-1]["decision"], "allow_stop")

            # 2. Switch settings.json to stop_hook_mode = "auto"
            (fs_home / "settings.json").write_text(
                json.dumps({"stop_hook_mode": "auto"}), encoding="utf-8"
            )

            # 2a. Guard: continuationActive=True must return {}
            proc, out, _ = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-stop-1",
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": True,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {})

            # 2b. Guard: terminationReason != NO_TOOL_CALL must return {}
            proc, out, _ = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-stop-1",
                    "terminationReason": "ERROR",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {})

            # 2c. Guard: fullyIdle=False must return {}
            proc, out, _ = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-stop-1",
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": False,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {})

            # 2d. Valid auto-mode checkpoint triggers continue ONCE
            proc, out, elapsed = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-stop-1",
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 1.0)
            self.assertEqual(out.get("decision"), "continue")
            self.assertIn("fullstack.py push-snapshot", out.get("reason", ""))

            # 2e. Second call NEVER repeats (checkpoint_fired=True guard)
            proc, out, _ = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-stop-1",
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {})

    def test_auto_mode_triggers_on_new_git_commit_for_registered_repo_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fs_home = root / "fullstack_home"
            repo_dir = root / "registered-repo"
            (repo_dir / ".git" / "refs" / "heads").mkdir(parents=True)
            (repo_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (repo_dir / ".git" / "refs" / "heads" / "main").write_text(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n", encoding="utf-8"
            )

            fs_home.mkdir(parents=True)
            (fs_home / "settings.json").write_text(
                json.dumps({"stop_hook_mode": "auto"}), encoding="utf-8"
            )
            (fs_home / "projects.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "projects": {
                            "reg-repo": {
                                "project": "Registered Repo",
                                "slug": "reg-repo",
                                "repo": str(repo_dir),
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            env = {
                "GEMINI_FULLSTACK_HOME": str(fs_home),
                "COLAB_GPU_BRIDGE_CONFIG": str(root / "missing.json"),
            }

            # SessionStart captures initial git HEAD SHA
            _run_hook_subprocess(
                "hooks/session_start.py",
                {"conversationId": "conv-git-1", "cwd": str(repo_dir), "workspacePaths": [str(repo_dir)]},
                env_overrides=env,
            )

            # Before any commit -> Stop allows cleanly
            proc, out, _ = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-git-1",
                    "cwd": str(repo_dir),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {})

            # Simulate new commit by advancing refs/heads/main
            (repo_dir / ".git" / "refs" / "heads" / "main").write_text(
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n", encoding="utf-8"
            )

            # Now Stop sees new commit on registered repo -> requests continue
            proc, out, elapsed = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-git-1",
                    "cwd": str(repo_dir),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertLess(elapsed, 1.0)
            self.assertEqual(out.get("decision"), "continue")

            # Unregistered repo with changed HEAD must NOT trigger continue
            unreg_dir = root / "unregistered-repo"
            (unreg_dir / ".git" / "refs" / "heads").mkdir(parents=True)
            (unreg_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (unreg_dir / ".git" / "refs" / "heads" / "main").write_text(
                "cccccccccccccccccccccccccccccccccccccccc\n", encoding="utf-8"
            )
            state_dir = fs_home / "state"
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "conv-git-unreg.json").write_text(
                json.dumps(
                    {
                        "initial_git_sha": "dddddddddddddddddddddddddddddddddddddddd",
                        "project_repo": str(unreg_dir),
                    }
                ),
                encoding="utf-8",
            )
            proc, out, _ = _run_hook_subprocess(
                "hooks/stop_checkpoint.py",
                {
                    "conversationId": "conv-git-unreg",
                    "cwd": str(unreg_dir),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                    "continuationActive": False,
                },
                env_overrides=env,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, {})


if __name__ == "__main__":
    unittest.main()
