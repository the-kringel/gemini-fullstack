#!/usr/bin/env python3
"""
Unit tests for colab-gpu-bridge v1.2 upgrade & gemini-fullstack Run Card integration.

Validates:
- 100% v1.1 backwards compatibility (CLI flags, routing, configure/status, multipart/zip)
- New `ml` subcommand routing, async `/jobs/python` execution, sync `/run/python` fallback, elapsed_sec
- `metrics.json` -> v1 `runcard.json` generation, fallback metrics, pending_runcards mirroring, size cap
- Secret safety (synthetic secrets constructed via concatenation; bridge token protection; relative artifacts)
- `--log-to-hub` handoff to `gemini-fullstack` (`fullstack.py log-run --file <runcard.json>`) & graceful skip
- `colab_integration/ml_train_template.py` end-to-end execution + Run Card compatibility
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import zipfile

PLUGIN_DIR = Path.home() / ".gemini" / "config" / "plugins" / "colab-gpu-bridge"
BRIDGE_SCRIPT = PLUGIN_DIR / "skills" / "colab-gpu-bridge" / "scripts" / "colab_bridge.py"
PLUGIN_JSON = PLUGIN_DIR / "plugin.json"
REPO_ROOT = Path(__file__).resolve().parent.parent
ML_TEMPLATE = REPO_ROOT / "colab_integration" / "ml_train_template.py"


def _load_bridge_module():
    spec = importlib.util.spec_from_file_location("colab_bridge_v12", BRIDGE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_zip_bytes(file_map: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in file_map.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            zf.writestr(name, data)
    return buf.getvalue()


class _FakeHTTPResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None):
        self._body = body
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class TestColabBridgeUpgradeV12(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _load_bridge_module()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_colab_v12_")
        self.tmp_dir = Path(self._tmp.name)
        self.fake_cfg_path = self.tmp_dir / "colab_gpu_bridge.json"
        self.cfg_patcher = mock.patch.object(self.bridge, "CONFIG_PATH", self.fake_cfg_path)
        self.cfg_patcher.start()
        self.addCleanup(self.cfg_patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _run_cli(self, argv: list[str], env_overrides: dict[str, str | None] | None = None) -> tuple[int, str, str]:
        parser = self.bridge.build_parser()
        args = parser.parse_args(argv)
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        old_env: dict[str, str | None] = {}
        if env_overrides:
            for k, v in env_overrides.items():
                old_env[k] = os.environ.get(k)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc = args.func(args)
        finally:
            for k, prev in old_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
        return rc, stdout_buf.getvalue(), stderr_buf.getvalue()

    # ------------------------------------------------------------------
    # 1. Plugin Manifest & v1.1 Backwards Compatibility
    # ------------------------------------------------------------------

    def test_plugin_manifest_upgraded_to_v12(self) -> None:
        manifest = json.loads(PLUGIN_JSON.read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "colab-gpu-bridge")
        self.assertEqual(manifest["version"], "1.2.0")
        desc = manifest["description"].lower()
        self.assertIn("ml", desc)
        self.assertIn("run card", desc)
        prompts_joined = " ".join(manifest.get("suggestedPrompts", [])).lower()
        self.assertIn("pytorch", prompts_joined)
        self.assertIn("run card", prompts_joined)

    def test_v11_parser_backwards_compatibility(self) -> None:
        p = self.bridge.build_parser()

        a_cfg = p.parse_args(["configure", "--url", "https://demo.trycloudflare.com", "--token", "tok123", "--blender-path", "/usr/bin/blender"])
        self.assertEqual(a_cfg.command, "configure")
        self.assertEqual(a_cfg.url, "https://demo.trycloudflare.com")

        a_stat = p.parse_args(["status"])
        self.assertEqual(a_stat.command, "status")

        a_route = p.parse_args(["route", "--engine", "CYCLES", "--samples", "128", "--resolution", "1920x1080", "--frames", "1", "--heavy"])
        self.assertEqual(a_route.command, "route")
        self.assertEqual(a_route.kind, "blender")
        self.assertTrue(a_route.heavy)

        a_bl = p.parse_args([
            "blender", "--script", "scene.py", "--blend", "base.blend",
            "--assets", "a.png", "b.glb", "--target", "auto", "--engine", "CYCLES",
            "--samples", "64", "--resolution", "1280x720", "--frames", "1",
            "--out", "./bridge_outputs", "--save-to-drive", "proj", "--extra-args", "--foo 1", "--timeout", "900",
        ])
        self.assertEqual(a_bl.command, "blender")
        self.assertIsNone(a_bl.project)
        self.assertFalse(a_bl.log_to_hub)

        a_py = p.parse_args(["python", "--script", "job.py", "--assets", "in.png", "--out", "./out", "--extra-args", "--x 2"])
        self.assertEqual(a_py.command, "python")
        self.assertIsNone(a_py.project)
        self.assertFalse(a_py.log_to_hub)

    def test_v11_decide_target_backwards_compatibility(self) -> None:
        dt = self.bridge.decide_target

        # Positional v1.1 signature (8 args, no kind)
        target, _ = dt("auto", "CYCLES", 32, "1280x720", 1, False, "/bin/blender", True)
        self.assertEqual(target, "local")

        target, _ = dt("auto", "CYCLES", 128, "1280x720", 1, False, "/bin/blender", True)
        self.assertEqual(target, "colab")

        target, _ = dt("auto", "CYCLES", 32, "1920x1080", 1, False, "/bin/blender", True)
        self.assertEqual(target, "colab")

        target, _ = dt("auto", "CYCLES", 32, "1280x720", 10, False, "/bin/blender", True)
        self.assertEqual(target, "colab")

        target, _ = dt("auto", "CYCLES", 32, "1280x720", 1, True, "/bin/blender", True)
        self.assertEqual(target, "colab")

        target, _ = dt("auto", "BLENDER_EEVEE_NEXT", 64, "1920x1080", 1, False, "/bin/blender", True)
        self.assertEqual(target, "local")

        target, _ = dt("auto", "CYCLES", 32, "1280x720", 1, False, None, True)
        self.assertEqual(target, "colab")

        target, _ = dt("auto", "CYCLES", 128, "1920x1080", 1, False, "/bin/blender", False)
        self.assertEqual(target, "local")

        with self.assertRaises(RuntimeError):
            dt("auto", "CYCLES", 64, "1280x720", 1, False, None, False)

    def test_configure_and_status_never_expose_token(self) -> None:
        secret_tok = "bridge-tok-" + "Z9y8X7w6V5u4T3s2R1"
        rc, out, _ = self._run_cli(["configure", "--url", "https://example.trycloudflare.com/", "--token", secret_tok])
        self.assertEqual(rc, 0)
        self.assertNotIn(secret_tok, out)
        saved = json.loads(self.fake_cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["url"], "https://example.trycloudflare.com")
        self.assertEqual(saved["token"], secret_tok)

        with mock.patch.object(self.bridge, "colab_health", return_value=(True, {"status": "ok", "gpu": "NVIDIA L4"})), \
             mock.patch.object(self.bridge, "find_local_blender", return_value=None):
            rc2, out2, _ = self._run_cli(["status"])
        self.assertEqual(rc2, 0)
        self.assertNotIn(secret_tok, out2)
        payload = json.loads(out2)
        self.assertEqual(payload["bridge_version"], "1.2.0")
        self.assertTrue(payload["colab"]["configured"])
        self.assertTrue(payload["colab"]["reachable"])

    def test_extract_zip_blocks_zip_slip(self) -> None:
        zbytes = _make_zip_bytes({
            "safe/metrics.json": '{"accuracy": 0.9}',
            "../escape.txt": "should not escape",
        })
        out_dir = self.tmp_dir / "zip_out"
        extracted = self.bridge._extract_zip(zbytes, out_dir)
        self.assertEqual(len(extracted), 1)
        self.assertTrue((out_dir / "safe" / "metrics.json").is_file())
        self.assertFalse((self.tmp_dir / "escape.txt").exists())

    def test_v11_python_without_project_does_not_create_runcard(self) -> None:
        script = self.tmp_dir / "job.py"
        script.write_text("print('hi')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "py_out"

        fake_result = {
            "target": "colab",
            "mode": "async",
            "job_id": "abc123",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": None,
            "files": [str((out_dir / "bridge_stdout.log").resolve())],
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bridge_stdout.log").write_text("hi\n", encoding="utf-8")

        with mock.patch.object(self.bridge, "post_job_to_colab", return_value=fake_result):
            rc, out, _ = self._run_cli(["python", "--script", str(script), "--out", str(out_dir)])

        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["target"], "colab")
        self.assertNotIn("runcard_path", data)
        self.assertFalse((out_dir / "runcard.json").exists())

    # ------------------------------------------------------------------
    # 2. `ml` Subcommand Routing, Flags & Async Execution
    # ------------------------------------------------------------------

    def test_ml_subcommand_parser_and_routing(self) -> None:
        p = self.bridge.build_parser()
        args = p.parse_args([
            "ml", "--script", "train.py", "--assets", "data.csv",
            "--project", "Demo ML", "--run-id", "ml-exp-01",
            "--notes", "test note", "--save-to-drive", "demo/exp1",
            "--extra-args", "--epochs 5", "--log-to-hub",
        ])
        self.assertEqual(args.command, "ml")
        self.assertEqual(args.out, "./ml_outputs")
        self.assertEqual(args.project, "Demo ML")
        self.assertEqual(args.run_id, "ml-exp-01")
        self.assertTrue(args.log_to_hub)

        target, reason = self.bridge.decide_target(
            "auto", "CYCLES", 64, "1280x720", 1, False, "/bin/blender", True, kind="ml"
        )
        self.assertEqual(target, "colab")
        self.assertIn("CUDA", reason)

        with self.assertRaises(RuntimeError):
            self.bridge.decide_target(
                "auto", "CYCLES", 64, "1280x720", 1, False, "/bin/blender", False, kind="ml"
            )

        with mock.patch.object(self.bridge, "colab_health", return_value=(True, {"gpu": "NVIDIA L4"})), \
             mock.patch.object(self.bridge, "find_local_blender", return_value="/bin/blender"):
            rc, out, _ = self._run_cli(["route", "--kind", "ml"])
        self.assertEqual(rc, 0)
        routed = json.loads(out)
        self.assertEqual(routed["target"], "colab")
        self.assertEqual(routed["kind"], "ml")

    def test_ml_async_end_to_end_metrics_and_runcard(self) -> None:
        token = "unit-test-token-" + "1234567890abcdef"
        self.bridge.save_config({"url": "https://mock-colab.trycloudflare.com", "token": token})

        script = self.tmp_dir / "train.py"
        script.write_text("print('training')\n", encoding="utf-8")
        asset = self.tmp_dir / "dataset.csv"
        asset.write_text("x,y\n1.0,1\n", encoding="utf-8")
        out_dir = self.tmp_dir / "ml_out"
        fs_home = self.tmp_dir / "fullstack_home"
        fs_home.mkdir()

        result_zip = _make_zip_bytes({
            "metrics.json": json.dumps({
                "eval_loss": 0.1842,
                "accuracy": 0.935,
                "samples_per_sec": 8420.5,
                "epochs": 5,
            }),
            "model_best.pt": b"PT_CHECKPOINT_BYTES",
            "bridge_stdout.log": "Epoch 5/5 done\n",
        })

        seen_requests: list[tuple[str, str]] = []

        def fake_urlopen(req, timeout=30):
            url = req.full_url
            method = req.get_method()
            seen_requests.append((method, url))
            self.assertEqual(req.headers.get("Authorization"), f"Bearer {token}")
            if url.endswith("/jobs/python") and method == "POST":
                body_text = req.data.decode("utf-8", errors="replace")
                self.assertIn("--epochs 5", body_text)
                self.assertIn("dataset.csv", body_text)
                return _FakeHTTPResponse(json.dumps({"job_id": "mljob99", "status": "running"}).encode("utf-8"))
            if url.endswith("/jobs/mljob99") and method == "GET":
                return _FakeHTTPResponse(json.dumps({"job_id": "mljob99", "status": "done"}).encode("utf-8"))
            if url.endswith("/jobs/mljob99/result") and method == "GET":
                return _FakeHTTPResponse(
                    result_zip,
                    headers={
                        "X-Bridge-Exit-Code": "0",
                        "X-Bridge-Drive-Path": "/content/drive/MyDrive/Antigravity_3D_Outputs/vision/exp1",
                    },
                )
            if url.endswith("/health") and method == "GET":
                return _FakeHTTPResponse(json.dumps({"status": "ok", "gpu": "NVIDIA L4, 23034 MiB"}).encode("utf-8"))
            raise AssertionError(f"Unexpected HTTP request: {method} {url}")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch("time.sleep", return_value=None):
            rc, out, _ = self._run_cli(
                [
                    "ml",
                    "--script", str(script),
                    "--assets", str(asset),
                    "--project", "Vision Classifier",
                    "--run-id", "ml-exp-001",
                    "--notes", "Baseline AdamW run",
                    "--extra-args", "--epochs 5",
                    "--save-to-drive", "vision/exp1",
                    "--out", str(out_dir),
                    "--log-to-hub",
                ],
                env_overrides={
                    "GEMINI_FULLSTACK_HOME": str(fs_home),
                    "GEMINI_FULLSTACK_PLUGIN_ROOT": str(self.tmp_dir / "not_installed"),
                },
            )

        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "ml")
        self.assertEqual(payload["target"], "colab")
        self.assertEqual(payload["mode"], "async")
        self.assertIn("elapsed_sec", payload)
        self.assertEqual(payload["hub_log"], "skipped (gemini-fullstack not installed)")
        self.assertTrue(any(u.endswith("/jobs/python") for _, u in seen_requests))

        # Inspect emitted runcard.json
        runcard_path = Path(payload["runcard_path"])
        self.assertTrue(runcard_path.is_file())
        card = json.loads(runcard_path.read_text(encoding="utf-8"))
        self.assertEqual(card["version"], 1)
        self.assertEqual(card["schema_version"], 1)
        self.assertEqual(card["project"], "vision-classifier")
        self.assertEqual(card["project_slug"], "vision-classifier")
        self.assertEqual(card["run_id"], "ml-exp-001")
        self.assertEqual(card["kind"], "ml")
        self.assertRegex(card["created_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertEqual(card["gpu"], "NVIDIA L4, 23034 MiB")
        self.assertIsInstance(card["elapsed_sec"], (int, float))
        self.assertEqual(card["metrics"]["eval_loss"], 0.1842)
        self.assertEqual(card["metrics"]["accuracy"], 0.935)
        self.assertEqual(card["metrics"]["samples_per_sec"], 8420.5)
        self.assertEqual(card["metrics"]["epochs"], 5)
        self.assertEqual(card["drive_path"], "/content/drive/MyDrive/Antigravity_3D_Outputs/vision/exp1")
        self.assertEqual(card["notes"], "Baseline AdamW run")
        self.assertIn("model_best.pt", card["artifacts"])
        self.assertNotIn("runcard.json", card["artifacts"])
        # Ensure relative artifacts only (no host paths leaked)
        for art in card["artifacts"]:
            self.assertFalse(Path(art).is_absolute(), f"Artifact path must be relative: {art}")
            self.assertNotIn("\\", art)

        # Ensure pending_runcards mirror was created
        pending_path = Path(payload["pending_runcard_path"])
        self.assertTrue(pending_path.is_file())
        self.assertEqual(pending_path.parent, (fs_home / "pending_runcards").resolve())
        self.assertEqual(json.loads(pending_path.read_text(encoding="utf-8")), card)

        # Cross-check against core/run_cards.py if available in repo
        try:
            sys.path.insert(0, str(REPO_ROOT))
            from core.run_cards import validate_run_card  # type: ignore
            validated = validate_run_card(card)
            self.assertEqual(validated["run_id"], "ml-exp-001")
        except ImportError:
            pass
        finally:
            if str(REPO_ROOT) in sys.path:
                sys.path.remove(str(REPO_ROOT))

    def test_ml_sync_fallback_on_404(self) -> None:
        self.bridge.save_config({"url": "https://legacy-colab.trycloudflare.com", "token": "legacy-tok-987654321"})
        script = self.tmp_dir / "train.py"
        script.write_text("print('legacy')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "legacy_out"
        zbytes = _make_zip_bytes({"bridge_stdout.log": "ok\n"})

        def fake_urlopen(req, timeout=30):
            if req.full_url.endswith("/jobs/python"):
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))
            if req.full_url.endswith("/run/python"):
                return _FakeHTTPResponse(zbytes, headers={"X-Bridge-Exit-Code": "0"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rc, out, _ = self._run_cli(["ml", "--script", str(script), "--out", str(out_dir)])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["mode"], "sync")
        self.assertEqual(data["kind"], "ml")

    # ------------------------------------------------------------------
    # 3. `metrics.json` -> `runcard.json` Schema, Fallbacks & Edge Cases
    # ------------------------------------------------------------------

    def test_emit_run_card_filters_non_numeric_and_booleans(self) -> None:
        out_dir = self.tmp_dir / "metrics_filter"
        out_dir.mkdir()
        (out_dir / "metrics.json").write_text(
            json.dumps({
                "eval_loss": 0.25,
                "epochs": 10,
                "converged": True,
                "model_name": "mlp",
                "nested": {"a": 1},
                "_gpu": "NVIDIA A100-SXM4-40GB",
            }),
            encoding="utf-8",
        )
        (out_dir / "weights.pt").write_bytes(b"123")

        runcard_path, card, pending_path = self.bridge.emit_run_card(
            project="My Awesome Project!",
            kind="ml",
            out_dir=out_dir,
            exit_code=0,
            elapsed_sec=12.3456,
            fullstack_home=self.tmp_dir / "nonexistent_fs_home",
        )
        self.assertTrue(runcard_path.is_file())
        self.assertIsNone(pending_path)
        self.assertEqual(card["project_slug"], "my-awesome-project")
        self.assertRegex(card["run_id"], r"^ml-\d{8}-\d{6}$")
        self.assertEqual(card["gpu"], "NVIDIA A100-SXM4-40GB")
        self.assertEqual(card["metrics"], {"eval_loss": 0.25, "epochs": 10})
        for v in card["metrics"].values():
            self.assertNotIsInstance(v, bool)
            self.assertIsInstance(v, (int, float))

    def test_emit_run_card_fallback_metrics_when_missing_or_corrupt(self) -> None:
        # Missing metrics.json
        out_missing = self.tmp_dir / "no_metrics"
        out_missing.mkdir()
        (out_missing / "render.png").write_bytes(b"PNG")
        (out_missing / "scene.blend").write_bytes(b"BLEND")

        _, card_a, _ = self.bridge.emit_run_card(
            project="Blender Scene",
            kind="blender",
            out_dir=out_missing,
            exit_code=0,
            elapsed_sec=9.5,
            fullstack_home=self.tmp_dir / "missing_home",
        )
        self.assertEqual(card_a["metrics"], {"exit_code": 0, "elapsed_sec": 9.5, "output_files": 2})

        # Corrupt metrics.json
        out_corrupt = self.tmp_dir / "bad_metrics"
        out_corrupt.mkdir()
        (out_corrupt / "metrics.json").write_text("{not valid json", encoding="utf-8")

        _, card_b, _ = self.bridge.emit_run_card(
            project="Blender Scene",
            kind="python",
            out_dir=out_corrupt,
            exit_code=2,
            elapsed_sec=4.2,
            fullstack_home=self.tmp_dir / "missing_home",
        )
        self.assertEqual(card_b["metrics"], {"exit_code": 2, "elapsed_sec": 4.2, "output_files": 1})

    def test_emit_run_card_rejects_invalid_run_id_and_kind(self) -> None:
        out_dir = self.tmp_dir / "invalid_test"
        out_dir.mkdir()
        with self.assertRaises(ValueError):
            self.bridge.emit_run_card(project="Demo", kind="ml", out_dir=out_dir, run_id="../escape")
        with self.assertRaises(ValueError):
            self.bridge.emit_run_card(project="Demo", kind="unknown", out_dir=out_dir)

    def test_emit_run_card_bounds_large_artifact_lists_under_16kb(self) -> None:
        out_dir = self.tmp_dir / "many_frames"
        out_dir.mkdir()
        fake_files = [str(out_dir / f"frame_{i:04d}_very_long_render_pass_name.png") for i in range(400)]

        runcard_path, card, _ = self.bridge.emit_run_card(
            project="Animation Sequence",
            kind="blender",
            out_dir=out_dir,
            files=fake_files,
            elapsed_sec=320.0,
            fullstack_home=self.tmp_dir / "missing_home",
        )
        raw_bytes = runcard_path.read_bytes()
        self.assertLessEqual(len(raw_bytes), self.bridge.MAX_RUN_CARD_BYTES)
        self.assertEqual(card["artifacts"][-1], "truncated_350_more_artifacts")

        # Confirm truncated Run Card also validates cleanly against core/run_cards.py
        try:
            sys.path.insert(0, str(REPO_ROOT))
            from core.run_cards import validate_run_card  # type: ignore
            validated = validate_run_card(card)
            self.assertEqual(validated["project"], "animation-sequence")
        except ImportError:
            pass
        finally:
            if str(REPO_ROOT) in sys.path:
                sys.path.remove(str(REPO_ROOT))

    # ------------------------------------------------------------------
    # 4. Secret Safety
    # ------------------------------------------------------------------

    def test_secret_safety_detection_and_runcard_rejection(self) -> None:
        # Synthetic secret strings constructed via concatenation (GitHub Secret Scanning safe)
        synthetic_secrets = [
            "AIza" + "Sy" + "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q",
            "ghp_" + "1234567890abcdef1234567890abcdef1234",
            "sk-" + "proj-" + "abcdef1234567890abcdef123456",
            "-----BEGIN " + "PRIVATE KEY-----\nabc\n-----END " + "PRIVATE KEY-----",
        ]
        fs_home = self.tmp_dir / "fs_secret_home"
        fs_home.mkdir()

        for idx, secret_val in enumerate(synthetic_secrets):
            findings = self.bridge.scan_secrets(f"leaked={secret_val}")
            self.assertTrue(findings, f"Expected secret scanner to catch synthetic secret #{idx}")

            out_dir = self.tmp_dir / f"secret_case_{idx}"
            out_dir.mkdir()
            with self.assertRaises(ValueError):
                self.bridge.emit_run_card(
                    project="Secret Guard",
                    kind="ml",
                    out_dir=out_dir,
                    notes=f"do not leak {secret_val}",
                    fullstack_home=fs_home,
                )
            self.assertFalse((out_dir / "runcard.json").exists())
            pending_dir = fs_home / "pending_runcards"
            if pending_dir.exists():
                self.assertEqual(list(pending_dir.glob("*")), [])

        # Also verify active Colab bridge token is caught via extra_secrets
        active_tok = "colab-bearer-" + "XyZ9876543210"
        out_tok = self.tmp_dir / "secret_bridge_tok"
        out_tok.mkdir()
        with self.assertRaises(ValueError):
            self.bridge.emit_run_card(
                project="Secret Guard",
                kind="python",
                out_dir=out_tok,
                notes=f"accidental token {active_tok}",
                extra_secrets=[active_tok],
                fullstack_home=fs_home,
            )
        self.assertFalse((out_tok / "runcard.json").exists())

    def test_cli_secret_in_notes_preserves_outputs_and_skips_hub(self) -> None:
        script = self.tmp_dir / "train.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "secret_cli_out"
        out_dir.mkdir()
        (out_dir / "model.pt").write_bytes(b"MODEL")

        fake_result = {
            "target": "colab",
            "mode": "async",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": None,
            "files": [str((out_dir / "model.pt").resolve())],
        }
        leaked = "ghp_" + "99887766554433221100aabbccddeeff1122"

        with mock.patch.object(self.bridge, "post_job_to_colab", return_value=fake_result), \
             mock.patch.object(self.bridge, "log_runcard_to_hub") as mock_hub:
            rc, out, err = self._run_cli([
                "ml", "--script", str(script), "--out", str(out_dir),
                "--project", "Safe Project", "--notes", f"token={leaked}", "--log-to-hub",
            ])

        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "model.pt").is_file())
        self.assertFalse((out_dir / "runcard.json").exists())
        mock_hub.assert_not_called()
        payload = json.loads(out)
        self.assertIn("runcard_error", payload)
        self.assertEqual(payload["hub_log"], "skipped (run card generation failed)")
        self.assertIn("Warning: Run Card skipped", err)

    # ------------------------------------------------------------------
    # 5. `--log-to-hub` Handoff Tests
    # ------------------------------------------------------------------

    def test_log_to_hub_invokes_fullstack_cli_successfully(self) -> None:
        plugin_root = self.tmp_dir / "fake_fullstack_plugin"
        plugin_root.mkdir()
        captured_file = self.tmp_dir / "captured_args.json"
        fake_cli = plugin_root / "fullstack.py"
        fake_cli.write_text(
            "import json, sys\n"
            f"open({str(captured_file)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n"
            "print(json.dumps({'uploaded': True, 'args': sys.argv[1:]}))\n",
            encoding="utf-8",
        )

        script = self.tmp_dir / "job.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "hub_ok_out"
        out_dir.mkdir()
        (out_dir / "metrics.json").write_text('{"accuracy": 0.99}', encoding="utf-8")

        fake_result = {
            "target": "colab",
            "mode": "async",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": None,
            "files": [str((out_dir / "metrics.json").resolve())],
        }

        with mock.patch.object(self.bridge, "post_job_to_colab", return_value=fake_result):
            rc, out, _ = self._run_cli(
                [
                    "ml", "--script", str(script), "--out", str(out_dir),
                    "--project", "Hub Test", "--run-id", "ml-hub-1", "--log-to-hub",
                ],
                env_overrides={
                    "GEMINI_FULLSTACK_PLUGIN_ROOT": str(plugin_root),
                    "GEMINI_FULLSTACK_HOME": str(self.tmp_dir / "no_home"),
                },
            )

        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertIsInstance(payload["hub_log"], dict)
        self.assertEqual(payload["hub_log"]["status"], "ok")
        self.assertTrue(payload["hub_log"]["response"]["uploaded"])

        invoked_args = json.loads(captured_file.read_text(encoding="utf-8"))
        self.assertEqual(invoked_args[0], "log-run")
        self.assertEqual(invoked_args[1], "--file")
        self.assertEqual(Path(invoked_args[2]).resolve(), (out_dir / "runcard.json").resolve())

    def test_log_to_hub_failure_does_not_fail_gpu_job(self) -> None:
        plugin_root = self.tmp_dir / "failing_fullstack_plugin"
        plugin_root.mkdir()
        (plugin_root / "fullstack.py").write_text(
            "import sys\nsys.stderr.write('hub offline\\n')\nsys.exit(2)\n",
            encoding="utf-8",
        )

        script = self.tmp_dir / "job.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "hub_fail_out"
        out_dir.mkdir()

        fake_result = {
            "target": "colab",
            "mode": "async",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": None,
            "files": [],
        }

        with mock.patch.object(self.bridge, "post_job_to_colab", return_value=fake_result):
            rc, out, _ = self._run_cli(
                [
                    "python", "--script", str(script), "--out", str(out_dir),
                    "--project", "Hub Fail Test", "--log-to-hub",
                ],
                env_overrides={
                    "GEMINI_FULLSTACK_PLUGIN_ROOT": str(plugin_root),
                    "GEMINI_FULLSTACK_HOME": str(self.tmp_dir / "no_home"),
                },
            )

        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertEqual(payload["hub_log"]["status"], "failed")
        self.assertIn("hub offline", payload["hub_log"]["error"])

    def test_log_to_hub_without_project_skips_gracefully(self) -> None:
        script = self.tmp_dir / "job.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "hub_noproj"
        out_dir.mkdir()

        fake_result = {
            "target": "colab",
            "mode": "async",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": None,
            "files": [],
        }
        with mock.patch.object(self.bridge, "post_job_to_colab", return_value=fake_result):
            rc, out, _ = self._run_cli(["python", "--script", str(script), "--out", str(out_dir), "--log-to-hub"])
        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertIn("skipped", payload["hub_log"])

    def test_blender_local_with_project_emits_runcard(self) -> None:
        script = self.tmp_dir / "scene.py"
        script.write_text("print('render')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "blender_out"
        out_dir.mkdir()
        (out_dir / "metrics.json").write_text('{"render_seconds": 14.2, "samples": 64}', encoding="utf-8")
        (out_dir / "hero.png").write_bytes(b"PNGDATA")

        fake_local = {
            "target": "local",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": None,
            "files": [
                str((out_dir / "hero.png").resolve()),
                str((out_dir / "metrics.json").resolve()),
            ],
        }

        with mock.patch.object(self.bridge, "find_local_blender", return_value="/bin/blender"), \
             mock.patch.object(self.bridge, "run_blender_local", return_value=fake_local):
            rc, out, _ = self._run_cli(
                [
                    "blender", "--script", str(script), "--target", "local",
                    "--out", str(out_dir), "--project", "Studio Render",
                    "--notes", "Clay check",
                ],
                env_overrides={"GEMINI_FULLSTACK_HOME": str(self.tmp_dir / "no_home")},
            )

        self.assertEqual(rc, 0)
        payload = json.loads(out)
        card = json.loads(Path(payload["runcard_path"]).read_text(encoding="utf-8"))
        self.assertEqual(card["kind"], "blender")
        self.assertEqual(card["metrics"], {"render_seconds": 14.2, "samples": 64})
        self.assertIn("hero.png", card["artifacts"])

    # ------------------------------------------------------------------
    # 6. `ml_train_template.py` End-to-End Contract Test
    # ------------------------------------------------------------------

    def test_ml_train_template_executes_and_emits_valid_runcard(self) -> None:
        self.assertTrue(ML_TEMPLATE.is_file(), f"Missing template: {ML_TEMPLATE}")
        out_dir = self.tmp_dir / "tpl_out"
        in_dir = self.tmp_dir / "tpl_in"
        in_dir.mkdir()

        # Test with synthetic data first
        env = os.environ.copy()
        env["BRIDGE_OUTPUT_DIR"] = str(out_dir)
        env["BRIDGE_INPUT_DIR"] = str(in_dir)
        env["BRIDGE_USE_GPU"] = "0"

        proc = subprocess.run(
            [sys.executable, str(ML_TEMPLATE), "--epochs", "2", "--num-samples", "160", "--num-features", "8", "--backend", "stdlib"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}\nstdout: {proc.stdout}")

        metrics_path = out_dir / "metrics.json"
        self.assertTrue(metrics_path.is_file())
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for key in ("train_loss", "eval_loss", "best_eval_loss", "accuracy", "epochs", "samples_per_sec", "train_seconds", "param_count"):
            self.assertIn(key, metrics)
            self.assertNotIsInstance(metrics[key], bool)
            self.assertIsInstance(metrics[key], (int, float))

        # Feed template outputs into colab_bridge.emit_run_card()
        runcard_path, card, _ = self.bridge.emit_run_card(
            project="Template Smoke",
            kind="ml",
            out_dir=out_dir,
            exit_code=0,
            elapsed_sec=metrics["train_seconds"],
            fullstack_home=self.tmp_dir / "no_home",
        )
        self.assertTrue(runcard_path.is_file())
        self.assertEqual(card["metrics"]["epochs"], 2)
        self.assertIn("metrics.json", card["artifacts"])
        self.assertIn("training_history.json", card["artifacts"])
        self.assertIn("checkpoint.json", card["artifacts"])

        # Also test CSV asset loading from BRIDGE_INPUT_DIR
        csv_file = in_dir / "tiny.csv"
        rows = ["f1,f2,label"] + [f"{i * 0.1:.2f},{-i * 0.1:.2f},{1 if i % 2 == 0 else 0}" for i in range(40)]
        csv_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
        out_csv = self.tmp_dir / "tpl_csv_out"
        env["BRIDGE_OUTPUT_DIR"] = str(out_csv)

        proc_csv = subprocess.run(
            [sys.executable, str(ML_TEMPLATE), "--epochs", "2", "--dataset", "tiny.csv", "--backend", "stdlib"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc_csv.returncode, 0, msg=f"stderr: {proc_csv.stderr}")
        self.assertTrue((out_csv / "metrics.json").is_file())

    def test_log_to_hub_live_with_real_fullstack_cli(self) -> None:
        real_cli = REPO_ROOT / "fullstack.py"
        if not real_cli.is_file():
            self.skipTest("fullstack.py not present in repo yet")

        fs_home = self.tmp_dir / "live_fs_home"
        fs_home.mkdir()
        script = self.tmp_dir / "train.py"
        script.write_text("print('live')\n", encoding="utf-8")
        out_dir = self.tmp_dir / "live_ml_out"
        out_dir.mkdir()
        (out_dir / "metrics.json").write_text(
            json.dumps({"eval_loss": 0.123, "accuracy": 0.97, "samples_per_sec": 5000.0}),
            encoding="utf-8",
        )

        fake_result = {
            "target": "colab",
            "mode": "async",
            "exit_code": 0,
            "output_dir": str(out_dir.resolve()),
            "drive_path": "/content/drive/MyDrive/Antigravity_3D_Outputs/live-demo",
            "files": [str((out_dir / "metrics.json").resolve())],
        }
        with mock.patch.object(self.bridge, "post_job_to_colab", return_value=fake_result):
            rc, out, _ = self._run_cli(
                [
                    "ml", "--script", str(script), "--out", str(out_dir),
                    "--project", "Live Integration Demo", "--run-id", "ml-live-01",
                    "--notes", "Verified against real fullstack.py", "--log-to-hub",
                ],
                env_overrides={
                    "GEMINI_FULLSTACK_HOME": str(fs_home),
                    "GEMINI_FULLSTACK_PLUGIN_ROOT": str(REPO_ROOT),
                },
            )

        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertIsInstance(payload["hub_log"], dict)
        self.assertEqual(payload["hub_log"]["status"], "ok", msg=f"hub_log={payload['hub_log']}")
        self.assertTrue((fs_home / "telemetry.jsonl").is_file())
        pending_files = list((fs_home / "pending_runcards").glob("*.json"))
        self.assertGreaterEqual(len(pending_files), 1)


if __name__ == "__main__":
    unittest.main()
