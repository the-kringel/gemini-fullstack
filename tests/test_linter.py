"""Unit tests for core.linter."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.linter import (
    MAX_PLAN_BYTES,
    MAX_SNAPSHOT_BYTES,
    LintError,
    ensure_frontmatter,
    format_timestamp_suffix,
    parse_frontmatter,
    safe_archive_path,
    scan_secrets,
    validate_plan_content,
    validate_slug,
    validate_snapshot_content,
    validate_tag,
)


class TestSecretScanning(unittest.TestCase):
    def test_catches_all_supported_secret_patterns_without_echoing_value(self) -> None:
        # Constructed via concatenation so secret scanners never flag synthetic fixtures.
        samples = [
            ("openai", "sk-" + "proj" + "A1b2C3d4E5f6G7h8I9j0K1L2"),
            ("hf", "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz"),
            ("ghp", "ghp_" + "1234567890abcdefghij1234567890abcdef"),
            ("gho", "gho_" + "abcdef1234567890abcdef1234567890abcd"),
            ("github_pat", "github_pat_" + "11ABCDEF0123456789_abcdefghijklmnop"),
            ("aws", "AKIA" + "IOSFODNN7EXAMPLE"),
            ("google", "AIza" + "SyDummyKeyValue1234567890abcdefghijk"),
            ("oauth", "GOCSPX-" + "AbCdEfGhIjKlMnOpQrStUv"),
            ("pem", "-----BEGIN " + "RSA PRIVATE KEY-----"),
            ("bearer", "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc123"),
            ("env_api_key", "MY_SERVICE_API_KEY=" + "super_secret_key_98765"),
            ("env_secret", "WEBHOOK_SECRET=\"" + "very_secret_val_12345\""),
            ("env_token", "CUSTOM_TOKEN=" + "tok_abcdef1234567890"),
            ("env_password", "PASSWORD=" + "CorrectHorseBattery99"),
            ("env_db_password", "DB_PASSWORD=" + "NotSoSecretFixture123"),
        ]

        for name, secret_text in samples:
            with self.subTest(pattern=name):
                findings = scan_secrets(f"config line: {secret_text}\n")
                self.assertTrue(findings, f"Expected secret finding for {name}")
                for finding in findings:
                    self.assertNotIn(secret_text, finding)

    def test_ignores_clean_text_and_env_placeholders(self) -> None:
        clean = "\n".join(
            [
                "# Architecture Plan",
                "Use Gemini 2.5 Pro with AI Studio Web or GitHub Hub.",
                "GITHUB_TOKEN=<your-token>",
                "GEMINI_API_KEY=${GEMINI_API_KEY}",
                "APP_SECRET=REDACTED",
                "PASSWORD=placeholder",
                "API_KEY=none",
            ]
        )
        self.assertEqual(scan_secrets(clean), [])


class TestIdentifiersAndValidation(unittest.TestCase):
    def test_validate_slug(self) -> None:
        self.assertEqual(validate_slug("my-project_01"), "my-project_01")
        self.assertEqual(validate_slug("a"), "a")
        for bad in ("", "../evil", "a/b", "a\\b", "UpperCase", "-leading", "trailing-", "con", "nul"):
            with self.subTest(slug=bad):
                with self.assertRaises(LintError):
                    validate_slug(bad)

    def test_validate_tag(self) -> None:
        self.assertIsNone(validate_tag(None))
        self.assertIsNone(validate_tag("   "))
        self.assertEqual(validate_tag("#my-project"), "#my-project")
        self.assertEqual(validate_tag("proj/sub-1"), "proj/sub-1")
        for bad in ("#", "#bad tag", "../escape", "#bad//tag", "#trailing/", "bad\\tag"):
            with self.subTest(tag=bad):
                with self.assertRaises(LintError):
                    validate_tag(bad)

    def test_validate_plan_content_size_secrets_and_strict_mode(self) -> None:
        plan_with_model_word = "---\nstatus: approved\n---\nUse Gemini and Claude for comparison.\n"
        validate_plan_content(plan_with_model_word)  # Default strict_model_words=False allows it.

        with self.assertRaises(LintError):
            validate_plan_content(plan_with_model_word, strict_model_words=True)

        with self.assertRaises(LintError):
            validate_plan_content("   \n")

        oversized = "a" * (MAX_PLAN_BYTES + 1)
        with self.assertRaises(LintError):
            validate_plan_content(oversized)

        leaked = "Plan with key " + "AIza" + "SyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6"
        with self.assertRaises(LintError):
            validate_plan_content(leaked)

    def test_validate_snapshot_content(self) -> None:
        validate_snapshot_content("# Snapshot\nAll green.\n")

        with self.assertRaises(LintError):
            validate_snapshot_content("x" * (MAX_SNAPSHOT_BYTES + 1))

        with self.assertRaises(LintError):
            validate_snapshot_content("Token: " + "ghp_" + "abcdefghijklmnopqrstuvwxyz123456")


class TestFrontmatterAndArchiving(unittest.TestCase):
    def test_parse_and_ensure_frontmatter_roundtrip(self) -> None:
        raw = "\ufeff---\r\nproject: demo-app\r\ntitle: \"Phase 1: Init\"\r\nauthor: dev\r\n---\r\n\r\n# Heading\r\nBody line.\r\n"
        meta, body = parse_frontmatter(raw)
        self.assertEqual(meta["project"], "demo-app")
        self.assertEqual(meta["title"], "Phase 1: Init")
        self.assertEqual(meta["author"], "dev")
        self.assertEqual(body, "# Heading\nBody line.\n")

        updated = ensure_frontmatter(raw, {"status": "approved", "updated": "2026-12-04T09:00:00Z"})
        meta2, body2 = parse_frontmatter(updated)
        self.assertEqual(meta2["project"], "demo-app")
        self.assertEqual(meta2["author"], "dev")
        self.assertEqual(meta2["status"], "approved")
        self.assertEqual(meta2["updated"], "2026-12-04T09:00:00Z")
        self.assertEqual(body2, "# Heading\nBody line.\n")

    def test_parse_without_frontmatter(self) -> None:
        raw = "# Just markdown\nNo frontmatter here."
        meta, body = parse_frontmatter(raw)
        self.assertEqual(meta, {})
        self.assertEqual(body, raw)

    def test_format_timestamp_suffix(self) -> None:
        dt_utc = datetime(2026, 4, 15, 14, 30, tzinfo=timezone.utc)
        self.assertEqual(format_timestamp_suffix(dt_utc), "-20260415-1430")

        tz_plus2 = timezone(timedelta(hours=2))
        dt_offset = datetime(2026, 4, 15, 16, 30, tzinfo=tz_plus2)
        self.assertEqual(format_timestamp_suffix(dt_offset), "-20260415-1430")

    def test_safe_archive_path_avoids_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            first = safe_archive_path(target, "plan.md")
            self.assertEqual(first, target / "old" / "plan.md")

            first.parent.mkdir(parents=True, exist_ok=True)
            first.write_text("v1", encoding="utf-8")

            second = safe_archive_path(target, "plan.md")
            self.assertNotEqual(second, first)
            self.assertEqual(second.parent, target / "old")
            self.assertTrue(second.name.startswith("plan ("))
            self.assertTrue(second.name.endswith(").md"))

            second.write_text("v2", encoding="utf-8")
            third = safe_archive_path(target, "plan.md")
            self.assertNotIn(third, {first, second})
            self.assertEqual(third.parent, target / "old")

            with self.assertRaises(LintError):
                safe_archive_path(target, "../escape.md")


if __name__ == "__main__":
    unittest.main()
