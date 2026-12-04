"""Unit tests for core.run_cards."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from core.run_cards import (
    VALID_KINDS,
    RunCardError,
    build_run_card,
    run_card_filename,
    validate_run_card,
    write_run_card_local,
)


class TestRunCards(unittest.TestCase):
    def test_build_and_validate_all_valid_kinds(self) -> None:
        for kind in sorted(VALID_KINDS):
            with self.subTest(kind=kind):
                card = build_run_card(
                    project="vision-lab",
                    run_id=f"run-{kind}-01",
                    metrics={"loss": 0.123, "epochs": 10},
                    kind=kind,
                    gpu="T4",
                    elapsed_sec=42.5,
                    artifacts=["renders/preview.png", "metrics.json"],
                    drive_url="https://drive.google.com/file/d/abc123/view",
                    drive_path="ML-Hub/vision-lab/run-01",
                    notes="Converged cleanly.",
                )
                self.assertEqual(card["kind"], kind)
                self.assertEqual(card["project"], "vision-lab")
                self.assertEqual(card["elapsed_sec"], 42.5)
                self.assertEqual(card["artifacts"], ["renders/preview.png", "metrics.json"])

    def test_rejects_invalid_kind_and_identifiers(self) -> None:
        with self.assertRaises(RunCardError):
            build_run_card("demo", "run-1", {"acc": 0.9}, kind="unsupported")
        with self.assertRaises(RunCardError):
            build_run_card("../bad", "run-1", {"acc": 0.9})
        with self.assertRaises(RunCardError):
            build_run_card("demo", "../run", {"acc": 0.9})

    def test_rejects_non_finite_and_bool_metrics(self) -> None:
        for bad_metrics in (
            {"ok": True},
            {"ok": False},
            {"loss": float("nan")},
            {"loss": float("inf")},
            {"loss": -math.inf},
            {"loss": "0.5"},
        ):
            with self.subTest(metrics=bad_metrics):
                with self.assertRaises(RunCardError):
                    build_run_card("demo", "run-1", bad_metrics)  # type: ignore[arg-type]

    def test_rejects_bad_elapsed_sec_artifacts_and_drive_url(self) -> None:
        with self.assertRaises(RunCardError):
            build_run_card("demo", "run-1", {"x": 1}, elapsed_sec=-1.0)
        with self.assertRaises(RunCardError):
            build_run_card("demo", "run-1", {"x": 1}, elapsed_sec=True)  # type: ignore[arg-type]
        with self.assertRaises(RunCardError):
            build_run_card("demo", "run-1", {"x": 1}, elapsed_sec=float("nan"))

        for bad_artifact in ("/etc/passwd", "C:\\Windows\\win.ini", "../secret.txt", "a/../b.png"):
            with self.subTest(artifact=bad_artifact):
                with self.assertRaises(RunCardError):
                    build_run_card("demo", "run-1", {"x": 1}, artifacts=[bad_artifact])

        for bad_url in ("http://drive.google.com/x", "file:///tmp/x", "https://example.com/has space"):
            with self.subTest(url=bad_url):
                with self.assertRaises(RunCardError):
                    build_run_card("demo", "run-1", {"x": 1}, drive_url=bad_url)

    def test_rejects_secrets_and_oversized_cards(self) -> None:
        synthetic_secret = "AIza" + "SyTestSecretValue1234567890abcdefghi"
        with self.assertRaises(RunCardError):
            build_run_card("demo", "run-1", {"x": 1}, notes=f"key={synthetic_secret}")

        with self.assertRaises(RunCardError):
            build_run_card("demo", "run-1", {"x": 1}, notes="x" * 20_000)

    def test_filename_and_local_atomic_write(self) -> None:
        card = validate_run_card(
            {
                "project": "demo-ml",
                "run_id": "exp-007",
                "kind": "ml",
                "created_at": "2026-12-04T09:39:03Z",
                "metrics": {"val_acc": 0.95},
            }
        )
        self.assertEqual(run_card_filename(card), "20261204T093903Z-exp-007.json")

        with tempfile.TemporaryDirectory() as tmp:
            written = write_run_card_local(card, Path(tmp) / "pending_runcards")
            self.assertTrue(written.is_file())
            self.assertEqual(written.name, "20261204T093903Z-exp-007.json")
            reloaded = json.loads(written.read_text(encoding="utf-8"))
            self.assertEqual(validate_run_card(reloaded), card)


if __name__ == "__main__":
    unittest.main()
