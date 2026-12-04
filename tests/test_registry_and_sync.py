"""Unit tests for core.config, core.drive_bridge, and core.hygiene."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core.config import (
    DEFAULT_SETTINGS,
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
from core.drive_bridge import (
    format_sheets_runcard_row,
    normalize_drive_doc_plan,
    prepare_aistudio_web_packet,
    prepare_notebook_source_packet,
)
from core.hygiene import run_hygiene
from core.linter import LintError, parse_frontmatter
from core.run_cards import validate_run_card


class TestConfigAndRegistry(unittest.TestCase):
    def test_fullstack_home_and_settings_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "fs_home"
            with mock.patch.dict(os.environ, {"GEMINI_FULLSTACK_HOME": str(home)}):
                self.assertEqual(get_fullstack_home(), home)

                settings = load_settings()
                self.assertEqual(settings["stop_hook_mode"], "advisory")
                self.assertEqual(settings["memory_mode"], "markdown")
                self.assertEqual(settings["handoff_mode"], "1A-github")
                self.assertEqual(settings["hub_branch"], "main")
                self.assertEqual(settings["drive_handoff_folder"], "AGY-Handoff")
                self.assertEqual(settings["drive_ml_hub_folder"], "ML-Hub")
                self.assertEqual(settings["default_offload_provider"], "auto")
                self.assertEqual(settings["daily_quota_soft_caps"], {"gemini_cli": 900, "aistudio_api": 200})
                self.assertIsNone(settings["hub_repo"])
                self.assertIsNone(settings["obsidian_vault"])
                self.assertTrue(settings["colab_bridge_path"].endswith("colab_bridge.py"))
                self.assertEqual(DEFAULT_SETTINGS["stop_hook_mode"], "advisory")

                updated = update_settings(
                    stop_hook_mode="auto",
                    memory_mode="obsidian",
                    handoff_mode="1B",
                    hub_repo="org/private-hub",
                )
                self.assertEqual(updated["stop_hook_mode"], "auto")
                self.assertEqual(updated["hub_repo"], "org/private-hub")
                self.assertEqual(load_settings()["hub_repo"], "org/private-hub")

                with self.assertRaises(ValueError):
                    update_settings(stop_hook_mode="invalid")
                with self.assertRaises(ValueError):
                    update_settings(memory_mode="notion")
                with self.assertRaises(ValueError):
                    update_settings(handoff_mode="2Z")

    def test_slugify_register_and_find_project_for_path(self) -> None:
        self.assertEqual(slugify("My Cool App v2!"), "my-cool-app-v2")
        with self.assertRaises(ValueError):
            slugify("!!!")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            reg_path = home / "projects.json"
            repo = root / "WorkSpace" / "AlphaRepo"
            nested = repo / "src" / "pkg"
            nested.mkdir(parents=True)

            entry = register_project(
                "Alpha Repo",
                repo,
                hub_repo="org/hub",
                notebook_id="nb-123",
                registry_path=reg_path,
            )
            self.assertEqual(entry["slug"], "alpha-repo")
            self.assertTrue((Path(entry["handoff_dir"]) / "old").is_dir())
            self.assertTrue((repo / ".ecosystem.json").is_file())
            self.assertIn("alpha-repo", load_registry(reg_path)["projects"])

            # Exact and ancestor directory matching
            found_nested = find_project_for_path(nested, registry_path=reg_path)
            self.assertIsNotNone(found_nested)
            assert found_nested is not None
            self.assertEqual(found_nested["slug"], "alpha-repo")

            # Case-insensitive matching on Windows
            if os.name == "nt":
                flipped = str(nested).swapcase()
                found_ci = find_project_for_path(flipped, registry_path=reg_path)
                self.assertIsNotNone(found_ci)
                assert found_ci is not None
                self.assertEqual(found_ci["slug"], "alpha-repo")

            # register_only=True should NOT create handoff_dir or .ecosystem.json
            repo_only = root / "OnlyRepo"
            repo_only.mkdir()
            entry_only = register_project(
                "Only Repo",
                repo_only,
                register_only=True,
                registry_path=reg_path,
            )
            self.assertFalse(Path(entry_only["handoff_dir"]).exists())
            self.assertFalse((repo_only / ".ecosystem.json").exists())

            # Fallback to .ecosystem.json for unregistered repo
            unreg_repo = root / "Unregistered"
            unreg_sub = unreg_repo / "sub"
            unreg_sub.mkdir(parents=True)
            (unreg_repo / ".ecosystem.json").write_text(
                json.dumps({"project": "Eco Fallback", "slug": "eco-fallback"}),
                encoding="utf-8",
            )
            found_eco = find_project_for_path(unreg_sub, registry_path=reg_path)
            self.assertIsNotNone(found_eco)
            assert found_eco is not None
            self.assertEqual(found_eco["slug"], "eco-fallback")

    def test_quota_reset_cap_50_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # Pre-seed stale UTC date ledger to verify automatic reset
            (home / "quota_ledger.json").write_text(
                json.dumps({"date": "1999-01-01", "counts": {"gemini_cli": 999}, "last_events": [{"old": True}]}),
                encoding="utf-8",
            )
            for idx in range(55):
                ledger = record_quota_event("gemini_cli", "offload", {"seq": idx}, home=home)

            self.assertEqual(ledger["counts"]["gemini_cli"], 55)
            self.assertEqual(len(ledger["last_events"]), 50)
            self.assertEqual(ledger["last_events"][0]["meta"]["seq"], 5)
            self.assertEqual(ledger["last_events"][-1]["meta"]["seq"], 54)

            summary = get_quota_summary(home=home)
            self.assertEqual(summary["counts"]["gemini_cli"], 55)
            self.assertEqual(summary["remaining"]["gemini_cli"], 845)
            self.assertEqual(summary["exceeded"], [])

            t_path = append_telemetry({"event": "pull", "count": 2}, home=home)
            lines = t_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            self.assertEqual(parsed["event"], "pull")
            self.assertIn("ts", parsed)


class TestDriveBridgeAndHygiene(unittest.TestCase):
    def test_drive_bridge_packets_normalization_and_sheets_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx_file = root / "notes.py"
            ctx_file.write_text("def hello():\n    return 'world'\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"GEMINI_FULLSTACK_HOME": str(root / "fs")}):
                ai_pkt = prepare_aistudio_web_packet(
                    "My Demo",
                    "Architecture Review",
                    "Compare SQLite vs Postgres for our workload.",
                    context_files=[ctx_file],
                    task_type="architecture",
                )
                ai_path = Path(ai_pkt["path"])
                self.assertTrue(ai_path.is_file())
                self.assertTrue(ai_path.name.startswith("ai-studio-architecture-review-"))
                self.assertIn("https://aistudio.google.com/", ai_pkt["content"])
                self.assertIn("projects/my-demo/inbox/", ai_pkt["content"])
                self.assertIn("def hello()", ai_pkt["content"])

                nb_pkt = prepare_notebook_source_packet(
                    "My Demo",
                    "Research Notes",
                    "Key findings from experiment 1.",
                    context_files=[ctx_file],
                )
                self.assertTrue(Path(nb_pkt["path"]).is_file())
                self.assertTrue(Path(nb_pkt["path"]).name.startswith("notebook-research-notes-"))

                # Secret in prompt is blocked
                with self.assertRaises(LintError):
                    prepare_aistudio_web_packet(
                        "My Demo",
                        "Bad",
                        "Use " + "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz",
                    )

            normalized = normalize_drive_doc_plan(
                "\ufeff# Exported Plan\r\nStep 1: Implement.\r\n",
                project="My Demo",
                title="Drive Plan",
                status="approved",
            )
            meta, body = parse_frontmatter(normalized)
            self.assertEqual(meta["project"], "my-demo")
            self.assertEqual(meta["title"], "Drive Plan")
            self.assertEqual(meta["status"], "approved")
            self.assertEqual(meta["source"], "google-drive")
            self.assertIn("# Exported Plan", body)

            card = validate_run_card(
                {
                    "project": "my-demo",
                    "run_id": "run-42",
                    "kind": "blender",
                    "created_at": "2026-12-04T09:00:00Z",
                    "gpu": "L4",
                    "elapsed_sec": 12.5,
                    "metrics": {"samples": 128, "psnr": 36.2},
                    "drive_path": "ML-Hub/my-demo/render.png",
                    "notes": "Clean render",
                }
            )
            row = format_sheets_runcard_row(card)
            self.assertEqual(
                row,
                [
                    "2026-12-04T09:00:00Z",
                    "my-demo",
                    "run-42",
                    "blender",
                    "L4",
                    "12.5",
                    '{"psnr":36.2,"samples":128}',
                    "ML-Hub/my-demo/render.png",
                    "Clean render",
                ],
            )

    def test_run_hygiene_archives_old_implemented_flags_stale_drafts_and_scans_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "handoffs"
            proj_dir = root / "alpha"
            old_dir = proj_dir / "old"
            deep_dir = proj_dir / "nested"
            old_dir.mkdir(parents=True)
            deep_dir.mkdir(parents=True)

            old_ts = time.time() - (20 * 86400)

            old_impl = proj_dir / "done.md"
            old_impl.write_text("---\nstatus: implemented\n---\nDone work.\n", encoding="utf-8")
            os.utime(old_impl, (old_ts, old_ts))

            # Pre-create collision in old/ to verify safe_archive_path prevents overwrite
            (old_dir / "done.md").write_text("existing archive", encoding="utf-8")

            fresh_impl = proj_dir / "recent.md"
            fresh_impl.write_text("---\nstatus: implemented\n---\nRecent work.\n", encoding="utf-8")

            stale_draft = proj_dir / "idea.md"
            stale_draft.write_text("---\nstatus: draft\n---\nOld idea.\n", encoding="utf-8")
            os.utime(stale_draft, (old_ts, old_ts))

            secret_active = proj_dir / "secret.md"
            secret_active.write_text(
                "---\nstatus: approved\n---\nOops " + "AKIA" + "IOSFODNN7EXAMPLE\n",
                encoding="utf-8",
            )

            # Files inside old/ and nested/ must be skipped
            (old_dir / "old-secret.md").write_text("AKIA" + "IOSFODNN7EXAMPLE", encoding="utf-8")
            (deep_dir / "deep-secret.md").write_text("AKIA" + "IOSFODNN7EXAMPLE", encoding="utf-8")

            dry_report = run_hygiene(root, max_age_days=14, dry_run=True)
            self.assertEqual(dry_report["scanned_files"], 4)
            self.assertEqual(len(dry_report["archived"]), 1)
            self.assertTrue(old_impl.exists())

            report = run_hygiene(root, max_age_days=14, dry_run=False)
            self.assertEqual(report["scanned_files"], 4)
            self.assertEqual(len(report["archived"]), 1)
            self.assertFalse(old_impl.exists())
            archived_dest = Path(report["archived"][0]["destination"])
            self.assertTrue(archived_dest.is_file())
            self.assertNotEqual(archived_dest.name, "done.md")
            self.assertEqual((old_dir / "done.md").read_text(encoding="utf-8"), "existing archive")

            self.assertTrue(fresh_impl.exists())
            self.assertEqual(len(report["stale_drafts"]), 1)
            self.assertEqual(Path(report["stale_drafts"][0]["path"]), stale_draft)

            self.assertEqual(len(report["secret_findings"]), 1)
            self.assertEqual(Path(report["secret_findings"][0]["path"]), secret_active)


if __name__ == "__main__":
    unittest.main()
