"""Unit tests for core.offloader and core.cli (pure stdlib, zero live network calls)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error

from core import cli, offloader
from core.config import get_quota_summary, load_settings, record_quota_event, update_settings
from core.linter import LintError


def _synthetic_google_key() -> str:
    return "AIza" + "Sy" + "D9xK2mP7qR4tV8wZ1bC5eF6gH3jL0nM9p"


def _synthetic_github_pat() -> str:
    return "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


class _FakeHTTPResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class DetectAvailablePoolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.fake_home = self.tmp_path / "home"
        self.fake_gemini = self.fake_home / ".gemini"
        self.fullstack_home = self.fake_gemini / "fullstack"
        self.fullstack_home.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_detects_all_seven_pools_and_never_leaks_secrets(self) -> None:
        # Set up fake plugins, colab bridge script + config, and ADC file
        plugins = self.fake_gemini / "config" / "plugins"
        (plugins / "gdrive").mkdir(parents=True)
        (plugins / "gdocs").mkdir(parents=True)

        colab_script = (
            plugins
            / "colab-gpu-bridge"
            / "skills"
            / "colab-gpu-bridge"
            / "scripts"
            / "colab_bridge.py"
        )
        colab_script.parent.mkdir(parents=True)
        colab_script.write_text("# mock bridge\n", encoding="utf-8")

        fake_secret_token = "tok_" + "secret_value_should_never_leak_999999"
        (self.fake_gemini / "colab_gpu_bridge.json").write_text(
            json.dumps({"url": "https://example.trycloudflare.com", "token": fake_secret_token}),
            encoding="utf-8",
        )

        adc_file = self.tmp_path / "adc.json"
        adc_file.write_text('{"type": "authorized_user"}', encoding="utf-8")

        fake_api_key = _synthetic_google_key()
        fake_env = {
            "GITHUB_TOKEN": _synthetic_github_pat(),
            "GEMINI_API_KEY": fake_api_key,
            "GOOGLE_APPLICATION_CREDENTIALS": str(adc_file),
            "GEMINI_FULLSTACK_HOME": str(self.fullstack_home),
        }
        settings = load_settings(path=self.fullstack_home / "settings.json")
        settings["hub_repo"] = "acme/private-hub"
        settings["colab_bridge_path"] = str(colab_script)

        def _fake_which(name: str) -> str | None:
            mapping = {
                "gh": "/usr/bin/gh",
                "gemini": "/usr/bin/gemini",
                "gemini-api": None,
                "gcloud": "/usr/bin/gcloud",
            }
            return mapping.get(name)

        with (
            mock.patch.object(offloader, "_gemini_config_root", return_value=self.fake_gemini),
            mock.patch.object(offloader.shutil, "which", side_effect=_fake_which),
        ):
            pools = offloader.detect_available_pools(
                settings,
                env=fake_env,
                home=self.fullstack_home,
            )

        expected_keys = {
            "github_hub",
            "gdrive_gdocs",
            "colab_gpu",
            "gemini_cli",
            "aistudio_api",
            "aistudio_web",
            "notebook_and_colab_mcp",
        }
        self.assertEqual(set(pools.keys()), expected_keys)
        self.assertTrue(pools["github_hub"]["ready"])
        self.assertEqual(pools["github_hub"]["auth_source"], "GITHUB_TOKEN")
        self.assertTrue(pools["gdrive_gdocs"]["ready"])
        self.assertTrue(pools["colab_gpu"]["ready"])
        self.assertTrue(pools["colab_gpu"]["token_configured"])
        self.assertTrue(pools["gemini_cli"]["ready"])
        self.assertTrue(pools["aistudio_api"]["ready"])
        self.assertEqual(pools["aistudio_api"]["mode"], "http-stdlib")
        self.assertTrue(pools["aistudio_web"]["ready"])
        self.assertEqual(pools["aistudio_web"]["mode"], "web-pro-drive-github")
        self.assertTrue(pools["notebook_and_colab_mcp"]["adc_exists"])
        self.assertTrue(pools["notebook_and_colab_mcp"]["gcloud_installed"])

        # Ensure raw secrets are NEVER echoed in pool status JSON
        serialized = json.dumps(pools)
        self.assertNotIn(fake_secret_token, serialized)
        self.assertNotIn(fake_api_key, serialized)
        self.assertNotIn(fake_env["GITHUB_TOKEN"], serialized)


class OffloadTaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.fullstack_home = self.tmp_path / "fullstack"
        self.fullstack_home.mkdir(parents=True, exist_ok=True)
        self._env_patch = mock.patch.dict(
            os.environ,
            {"GEMINI_FULLSTACK_HOME": str(self.fullstack_home)},
            clear=False,
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_refuses_secret_in_prompt_even_in_dry_run(self) -> None:
        leaked = _synthetic_google_key()
        with self.assertRaises(LintError) as ctx:
            offloader.offload_task(
                f"Please debug this key: {leaked}",
                provider="aistudio-web",
                dry_run=True,
                home=self.fullstack_home,
            )
        self.assertNotIn(leaked, str(ctx.exception))

    def test_refuses_secret_in_input_file(self) -> None:
        secret_file = self.tmp_path / "notes.txt"
        pat = _synthetic_github_pat()
        secret_file.write_text(f"token={pat}\n", encoding="utf-8")

        with self.assertRaises(LintError) as ctx:
            offloader.offload_task(
                "Summarize attached file.",
                provider="aistudio-web",
                input_files=[secret_file],
                home=self.fullstack_home,
            )
        self.assertIn("notes.txt", str(ctx.exception))
        self.assertNotIn(pat, str(ctx.exception))

    def test_auto_selects_gemini_cli_when_installed_and_under_cap(self) -> None:
        fake_proc = subprocess.CompletedProcess(
            args=["gemini"],
            returncode=0,
            stdout=json.dumps({"response": "Refactored clean code."}),
            stderr="",
        )
        out_file = self.tmp_path / "out.txt"
        with (
            mock.patch.object(
                offloader.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/gemini" if name == "gemini" else None,
            ),
            mock.patch.object(offloader.subprocess, "run", return_value=fake_proc) as run_mock,
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False),
        ):
            res = offloader.offload_task(
                "Review this module.",
                provider="auto",
                task_type="review",
                project="demo-app",
                out_path=out_file,
                home=self.fullstack_home,
            )

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["provider"], "gemini-cli")
        self.assertEqual(res["response"], "Refactored clean code.")
        self.assertEqual(out_file.read_text(encoding="utf-8"), "Refactored clean code.")
        run_mock.assert_called_once()
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[0], "/usr/bin/gemini")
        self.assertIn("--output-format", cmd)
        self.assertIn("json", cmd)

        quota = get_quota_summary(home=self.fullstack_home)
        self.assertEqual(quota["counts"].get("gemini_cli"), 1)

    def test_auto_falls_back_from_capped_cli_to_aistudio_api_with_429_503_retry(self) -> None:
        # Exhaust gemini_cli soft cap of 1
        update_settings(
            path=self.fullstack_home / "settings.json",
            daily_quota_soft_caps={"gemini_cli": 1, "aistudio_api": 50},
        )
        record_quota_event("gemini_cli", "offload:code", home=self.fullstack_home)

        attempts = {"n": 0}
        sleep_calls: list[float] = []

        def _fake_urlopen(req, timeout=None):
            attempts["n"] += 1
            self.assertEqual(req.get_header("X-goog-api-key"), "test-fake-api-key-value")
            if attempts["n"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    429,
                    "Too Many Requests",
                    hdrs={"Retry-After": "0.25"},  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "rate_limit"}'),
                )
            if attempts["n"] == 2:
                raise urllib.error.HTTPError(
                    req.full_url,
                    503,
                    "Service Unavailable",
                    hdrs={},  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "overloaded"}'),
                )
            return _FakeHTTPResponse(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "Structured API answer"}]}}
                    ],
                    "usageMetadata": {"totalTokenCount": 42},
                }
            )

        with (
            mock.patch.object(
                offloader.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/gemini" if name == "gemini" else None,
            ),
            mock.patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "test-fake-api-key-value"},
                clear=False,
            ),
            mock.patch.object(offloader.urllib.request, "urlopen", side_effect=_fake_urlopen),
            mock.patch.object(offloader, "_sleep", side_effect=sleep_calls.append),
        ):
            res = offloader.offload_task(
                "Explain architecture trade-offs.",
                provider="auto",
                task_type="code",
                home=self.fullstack_home,
            )

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["provider"], "aistudio-api")
        self.assertEqual(res["mode"], "http-stdlib")
        self.assertEqual(res["model"], offloader.DEFAULT_AISTUDIO_API_MODEL)
        self.assertEqual(res["response"], "Structured API answer")
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(sleep_calls, [0.25, 2.0])

        quota = get_quota_summary(home=self.fullstack_home)
        self.assertEqual(quota["counts"].get("aistudio_api"), 1)

    def test_aistudio_api_uses_gemini_api_cli_when_installed(self) -> None:
        fake_proc = subprocess.CompletedProcess(
            args=["gemini-api"],
            returncode=0,
            stdout=json.dumps(
                {
                    "id": "int-123",
                    "status": "completed",
                    "steps": [{"model_output": {"text": "CLI generated response"}}],
                }
            ),
            stderr="",
        )
        with (
            mock.patch.object(
                offloader.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/gemini-api" if name == "gemini-api" else None,
            ),
            mock.patch.object(offloader.subprocess, "run", return_value=fake_proc) as run_mock,
        ):
            res = offloader.offload_task(
                "Draft release notes.",
                provider="aistudio-api",
                model="gemini-4-hydrogen",
                home=self.fullstack_home,
            )

        self.assertEqual(res["provider"], "aistudio-api")
        self.assertEqual(res["mode"], "gemini-api-cli")
        self.assertEqual(res["response"], "CLI generated response")
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[:3], ["/usr/bin/gemini-api", "generate", "--stdin"])

    def test_auto_gracefully_falls_back_to_aistudio_web_without_api_keys(self) -> None:
        ctx_file = self.tmp_path / "context.py"
        ctx_file.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

        with (
            mock.patch.object(offloader.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False),
        ):
            res = offloader.offload_task(
                "Design unit test matrix for calculator.",
                provider="auto",
                project="calc-demo",
                input_files=[ctx_file],
                home=self.fullstack_home,
            )

        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["provider"], "aistudio-web")
        self.assertEqual(res["mode"], "web-pro-drive-github")
        packet_path = Path(res["packet_path"])
        self.assertTrue(packet_path.is_file())
        packet_text = packet_path.read_text(encoding="utf-8")
        self.assertIn("Design unit test matrix for calculator.", packet_text)
        self.assertIn("def add(a, b):", packet_text)
        self.assertIn("aistudio.google.com", res["instructions"])

        quota = get_quota_summary(home=self.fullstack_home)
        self.assertEqual(quota["counts"].get("aistudio_web"), 1)

    def test_aistudio_web_optional_hub_upload(self) -> None:
        update_settings(
            path=self.fullstack_home / "settings.json",
            hub_repo="acme/hub",
        )
        fake_client = mock.MagicMock()
        fake_client.push_offload_packet.return_value = {
            "path": "projects/demo/offloads/ai-studio/packet.md",
            "status": "uploaded",
        }
        with mock.patch.object(offloader, "GitHubHubClient", return_value=fake_client):
            res = offloader.offload_task(
                "Compare two caching strategies.",
                provider="aistudio-web",
                project="demo",
                push_to_hub=True,
                home=self.fullstack_home,
            )

        self.assertIsNotNone(res["hub_upload"])
        fake_client.push_offload_packet.assert_called_once()
        args, kwargs = fake_client.push_offload_packet.call_args
        self.assertEqual(args[0], "demo")
        self.assertEqual(kwargs.get("target"), "ai-studio")

    def test_dry_run_makes_no_writes_or_quota_changes(self) -> None:
        with (
            mock.patch.object(offloader.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False),
        ):
            res = offloader.offload_task(
                "Dry run prompt.",
                provider="auto",
                project="demo",
                dry_run=True,
                home=self.fullstack_home,
            )

        self.assertEqual(res["status"], "dry_run")
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["provider"], "aistudio-web")
        self.assertTrue(res["secrets_checked"])
        quota = get_quota_summary(home=self.fullstack_home)
        self.assertEqual(quota["counts"], {})

    def test_aistudio_api_exhausts_max_retries_on_persistent_503(self) -> None:
        attempts = {"n": 0}
        sleeps: list[float] = []

        def _always_503(req, timeout=None):
            attempts["n"] += 1
            raise urllib.error.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b"overloaded"),
            )

        with (
            mock.patch.object(offloader.shutil, "which", return_value=None),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False),
            mock.patch.object(offloader.urllib.request, "urlopen", side_effect=_always_503),
            mock.patch.object(offloader, "_sleep", side_effect=sleeps.append),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                offloader.offload_task(
                    "Retry exhaustion test.",
                    provider="aistudio-api",
                    home=self.fullstack_home,
                )

        self.assertEqual(attempts["n"], 4)  # 1 initial + 3 retries
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertIn("HTTP 503", str(ctx.exception))

    def test_aistudio_api_sends_json_schema_generation_config(self) -> None:
        captured_body: dict = {}

        def _capture_urlopen(req, timeout=None):
            captured_body.update(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": '{"score": 95}'}]}}
                    ]
                }
            )

        schema = {"type": "OBJECT", "properties": {"score": {"type": "INTEGER"}}}
        with (
            mock.patch.object(
                offloader.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/gemini" if name == "gemini" else None,
            ),
            mock.patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}, clear=False),
            mock.patch.object(offloader.urllib.request, "urlopen", side_effect=_capture_urlopen),
        ):
            res = offloader.offload_task(
                "Score this design.",
                provider="auto",
                json_schema=schema,
                home=self.fullstack_home,
            )

        self.assertEqual(res["provider"], "aistudio-api")
        self.assertEqual(res["response"], '{"score": 95}')
        self.assertEqual(
            captured_body["generationConfig"]["responseMimeType"],
            "application/json",
        )
        self.assertEqual(captured_body["generationConfig"]["responseSchema"], schema)

    def test_gemini_cli_plain_text_fallback(self) -> None:
        fake_proc = subprocess.CompletedProcess(
            args=["gemini"],
            returncode=0,
            stdout="Plain text response without JSON wrapper\n",
            stderr="",
        )
        with (
            mock.patch.object(
                offloader.shutil,
                "which",
                side_effect=lambda name: "/usr/bin/gemini" if name == "gemini" else None,
            ),
            mock.patch.object(offloader.subprocess, "run", return_value=fake_proc),
        ):
            res = offloader.offload_task(
                "Quick summary.",
                provider="gemini-cli",
                home=self.fullstack_home,
            )
        self.assertEqual(res["response"], "Plain text response without JSON wrapper")
        self.assertIsNone(res["raw"])


class UnifiedCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.fullstack_home = self.tmp_path / "fullstack"
        self.fullstack_home.mkdir(parents=True, exist_ok=True)
        self.repo_dir = self.tmp_path / "my-repo"
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self._env_patch = mock.patch.dict(
            os.environ,
            {"GEMINI_FULLSTACK_HOME": str(self.fullstack_home)},
            clear=False,
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with (
            mock.patch.object(cli.sys, "stdout", out_buf),
            mock.patch.object(cli.sys, "stderr", err_buf),
            mock.patch("sys.stdout", out_buf),
            mock.patch("sys.stderr", err_buf),
        ):
            code = cli.main(argv)
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_config_stop_mode_toggle_and_doctor(self) -> None:
        code, out, _ = self._run_cli(
            [
                "config",
                "--stop-mode",
                "auto",
                "--hub-repo",
                "acme/hub",
                "--default-offload",
                "aistudio-web",
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["settings"]["stop_hook_mode"], "auto")
        self.assertEqual(data["settings"]["hub_repo"], "acme/hub")
        self.assertEqual(data["settings"]["default_offload_provider"], "aistudio-web")

        # Toggle back with --json before subcommand too
        code2, out2, _ = self._run_cli(["--json", "config", "--stop-mode", "advisory"])
        self.assertEqual(code2, 0)
        self.assertEqual(json.loads(out2)["settings"]["stop_hook_mode"], "advisory")

        code3, out3, _ = self._run_cli(["doctor", "--json"])
        self.assertEqual(code3, 0)
        doc = json.loads(out3)
        self.assertIn("pools", doc)
        self.assertIn("aistudio_web", doc["pools"])
        self.assertIn("next_steps", doc)

    def test_init_status_log_run_detour_hygiene_enable_mcp(self) -> None:
        # 1. init writes .ecosystem.json
        code, out, _ = self._run_cli(
            ["init", "--project", "Vision Lab", "--repo", str(self.repo_dir), "--json"]
        )
        self.assertEqual(code, 0)
        init_data = json.loads(out)
        self.assertEqual(init_data["project"]["slug"], "vision-lab")
        self.assertTrue((self.repo_dir / ".ecosystem.json").is_file())

        # 2. log-run local-only
        code, out, _ = self._run_cli(
            [
                "log-run",
                "--cwd",
                str(self.repo_dir),
                "--run-id",
                "exp-001",
                "--kind",
                "ml",
                "--gpu",
                "L4",
                "--elapsed-sec",
                "42.5",
                "--metric",
                "val_loss=0.18",
                "--metric",
                "epochs=5",
                "--notes",
                "Baseline run",
                "--local-only",
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        run_data = json.loads(out)
        self.assertEqual(run_data["card"]["project"], "vision-lab")
        self.assertEqual(run_data["card"]["metrics"], {"val_loss": 0.18, "epochs": 5})
        self.assertTrue(Path(run_data["local_path"]).is_file())

        # 3. status detects active project & pending runcard
        code, out, _ = self._run_cli(["status", "--cwd", str(self.repo_dir), "--json"])
        self.assertEqual(code, 0)
        status_data = json.loads(out)
        self.assertEqual(status_data["project"]["slug"], "vision-lab")
        self.assertEqual(len(status_data["pending_runcards"]), 1)

        # 4. detour creates notebook source packet & records quota
        code, out, _ = self._run_cli(
            [
                "detour",
                "--cwd",
                str(self.repo_dir),
                "--title",
                "Loss Landscapes",
                "--question",
                "Compare cosine annealing vs warmup decay.",
                "--json",
            ]
        )
        self.assertEqual(code, 0)
        detour_data = json.loads(out)
        self.assertTrue(Path(detour_data["packet_path"]).is_file())
        self.assertGreaterEqual(len(detour_data["return_instructions"]), 3)
        self.assertEqual(
            get_quota_summary(home=self.fullstack_home)["counts"].get("notebook"),
            1,
        )

        # 5. hygiene dry-run
        code, out, _ = self._run_cli(["hygiene", "--dry-run", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "dry_run")

        # 6. enable-mcp dry-run
        code, out, _ = self._run_cli(["enable-mcp", "--dry-run", "--json"])
        self.assertEqual(code, 0)
        mcp_data = json.loads(out)
        self.assertEqual(mcp_data["status"], "dry_run")
        self.assertIn("mcpServers", mcp_data["config_preview"])

    def test_push_snapshot_and_pull_delegate_to_hub_client(self) -> None:
        update_settings(
            path=self.fullstack_home / "settings.json",
            hub_repo="acme/hub",
        )
        fake_client = mock.MagicMock()
        fake_client.push_snapshot.return_value = {"status": "dry_run", "path": "projects/demo/snapshot.md"}
        fake_client.pull_plans.return_value = {"pulled": [], "dry_run": True}

        with (
            mock.patch.object(cli, "GitHubHubClient", return_value=fake_client),
            mock.patch.object(cli, "_detect_git_sha", return_value="abc1234"),
        ):
            code, out, _ = self._run_cli(
                [
                    "push-snapshot",
                    "--project",
                    "Demo",
                    "--content",
                    "# Demo Snapshot\n\nAll tests passing.\n",
                    "--dry-run",
                    "--json",
                ]
            )
            self.assertEqual(code, 0)
            snap_data = json.loads(out)
            self.assertEqual(snap_data["git_sha"], "abc1234")
            fake_client.push_snapshot.assert_called_once()

            code2, out2, _ = self._run_cli(["pull", "--dry-run", "--json"])
            self.assertEqual(code2, 0)
            self.assertEqual(json.loads(out2)["status"], "dry_run")
            fake_client.pull_plans.assert_called_once()

    def test_detour_refuses_secrets_and_register_skips_ecosystem_file(self) -> None:
        reg_repo = self.tmp_path / "reg-only-repo"
        reg_repo.mkdir()
        code, out, _ = self._run_cli(
            ["register", "--project", "RegOnly", "--repo", str(reg_repo), "--json"]
        )
        self.assertEqual(code, 0)
        self.assertFalse((reg_repo / ".ecosystem.json").exists())

        secret = _synthetic_google_key()
        code_bad, out_bad, _ = self._run_cli(
            [
                "detour",
                "--project",
                "RegOnly",
                "--question",
                f"Research this leaked key {secret}",
                "--json",
            ]
        )
        self.assertEqual(code_bad, 1)
        err_payload = json.loads(out_bad)
        self.assertEqual(err_payload["status"], "error")
        self.assertEqual(err_payload["error_type"], "LintError")
        self.assertNotIn(secret, out_bad)


if __name__ == "__main__":
    unittest.main()
