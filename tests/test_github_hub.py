"""Unit tests for core.github_hub using an in-memory fake GitHub REST transport."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

from core.github_hub import (
    GitHubHubClient,
    GitHubHubError,
    _SafeRedirectHandler,
    render_projects_index,
    resolve_github_token,
)
from core.linter import LintError
from core.run_cards import build_run_card


def _sha_for_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class FakeGitHubTransport:
    """In-memory mock for GitHub Git Trees and Contents REST APIs."""

    def __init__(self, initial_files: dict[str, str] | None = None) -> None:
        self.files: dict[str, str] = dict(initial_files or {})
        self.operations: list[tuple[str, str]] = []
        self.conflict_counts: dict[str, int] = {}
        self.on_conflict_mutate: dict[str, str] = {}
        self.fail_put_prefix: str | None = None

    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urllib.parse.urlsplit(url)
        path = parsed.path

        if "/git/trees/" in path and method == "GET":
            self.operations.append(("TREE", path))
            tree = [
                {"path": rel_path, "type": "blob", "sha": _sha_for_text(text)}
                for rel_path, text in sorted(self.files.items())
            ]
            return 200, {}, json.dumps({"tree": tree}).encode("utf-8")

        marker = "/contents/"
        if marker not in path:
            return 404, {}, json.dumps({"message": "Not Found"}).encode("utf-8")

        rel_path = urllib.parse.unquote(path.split(marker, 1)[1])
        self.operations.append((method, rel_path))

        if method == "GET":
            if rel_path not in self.files:
                return 404, {}, json.dumps({"message": "Not Found"}).encode("utf-8")
            text = self.files[rel_path]
            encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
            payload = {
                "path": rel_path,
                "sha": _sha_for_text(text),
                "encoding": "base64",
                "content": encoded,
            }
            return 200, {}, json.dumps(payload).encode("utf-8")

        if method == "PUT":
            if self.fail_put_prefix and rel_path.startswith(self.fail_put_prefix):
                return 500, {}, json.dumps({"message": "Simulated archive failure"}).encode("utf-8")

            remaining_conflicts = self.conflict_counts.get(rel_path, 0)
            if remaining_conflicts > 0:
                self.conflict_counts[rel_path] = remaining_conflicts - 1
                if rel_path in self.on_conflict_mutate:
                    self.files[rel_path] = self.on_conflict_mutate[rel_path]
                return 409, {}, json.dumps({"message": "SHA conflict"}).encode("utf-8")

            data = json.loads((body or b"{}").decode("utf-8"))
            if rel_path in self.files:
                expected_sha = _sha_for_text(self.files[rel_path])
                if data.get("sha") != expected_sha:
                    return 409, {}, json.dumps({"message": "Stale SHA"}).encode("utf-8")

            decoded = base64.b64decode(data["content"].encode("ascii")).decode("utf-8")
            created = rel_path not in self.files
            self.files[rel_path] = decoded
            return (
                201 if created else 200,
                {},
                json.dumps({"content": {"path": rel_path, "sha": _sha_for_text(decoded)}}).encode("utf-8"),
            )

        if method == "DELETE":
            if rel_path not in self.files:
                return 404, {}, json.dumps({"message": "Not Found"}).encode("utf-8")
            data = json.loads((body or b"{}").decode("utf-8"))
            if data.get("sha") != _sha_for_text(self.files[rel_path]):
                return 409, {}, json.dumps({"message": "Stale SHA on delete"}).encode("utf-8")
            del self.files[rel_path]
            return 200, {}, json.dumps({"commit": {"sha": "deleted"}}).encode("utf-8")

        return 405, {}, json.dumps({"message": "Method Not Allowed"}).encode("utf-8")


class TestTokenAndRedirects(unittest.TestCase):
    def test_resolve_github_token_precedence(self) -> None:
        explicit = "ghp_" + "explicitTokenValue1234567890"
        env_primary = "ghp_" + "envPrimaryToken123456789012"
        env_secondary = "gho_" + "envSecondaryToken1234567890"
        cli_token = "ghp_" + "ghCliSubprocessToken1234567"

        self.assertEqual(resolve_github_token(explicit), explicit)

        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": env_primary, "GH_TOKEN": env_secondary}, clear=True):
            self.assertEqual(resolve_github_token(), env_primary)

        with mock.patch.dict(os.environ, {"GH_TOKEN": env_secondary}, clear=True):
            self.assertEqual(resolve_github_token(), env_secondary)

        completed = subprocess.CompletedProcess(args=["gh", "auth", "token"], returncode=0, stdout=cli_token + "\n", stderr="")
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("subprocess.run", return_value=completed):
                self.assertEqual(resolve_github_token(), cli_token)

        failed = subprocess.CompletedProcess(args=["gh", "auth", "token"], returncode=1, stdout="", stderr="not logged in")
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("subprocess.run", return_value=failed):
                with self.assertRaises(GitHubHubError):
                    resolve_github_token()

    def test_safe_redirect_handler_strips_auth_on_cross_origin_only(self) -> None:
        handler = _SafeRedirectHandler()
        auth_val = "Bearer " + "synthetic_redirect_token_1234567890"

        req_same = urllib.request.Request(
            "https://api.github.com/repos/org/hub/contents/a",
            headers={"Authorization": auth_val, "Accept": "application/json"},
        )
        same_redirect = handler.redirect_request(
            req_same, None, 302, "Found", {}, "https://api.github.com/repos/org/hub/contents/b"
        )
        self.assertIsNotNone(same_redirect)
        assert same_redirect is not None
        self.assertEqual(same_redirect.get_header("Authorization"), auth_val)

        req_cross = urllib.request.Request(
            "https://api.github.com/repos/org/hub/contents/a",
            headers={"Authorization": auth_val, "Accept": "application/json"},
        )
        cross_redirect = handler.redirect_request(
            req_cross, None, 302, "Found", {}, "https://downloads.other-host.example/file"
        )
        self.assertIsNotNone(cross_redirect)
        assert cross_redirect is not None
        self.assertIsNone(cross_redirect.get_header("Authorization"))
        self.assertEqual(cross_redirect.get_header("Accept"), "application/json")


class TestGitHubHubClient(unittest.TestCase):
    def test_ensure_hub_skeleton_and_idempotency(self) -> None:
        transport = FakeGitHubTransport()
        client = GitHubHubClient("acme/fullstack-hub", transport=transport)

        dry = client.ensure_hub_skeleton(dry_run=True)
        self.assertEqual(sorted(dry["created"]), ["README.md", "projects/INDEX.md"])
        self.assertEqual(transport.files, {})

        res1 = client.ensure_hub_skeleton()
        self.assertEqual(sorted(res1["created"]), ["README.md", "projects/INDEX.md"])
        self.assertIn("README.md", transport.files)
        self.assertIn("projects/INDEX.md", transport.files)

        res2 = client.ensure_hub_skeleton()
        self.assertEqual(res2["created"], [])
        self.assertEqual(sorted(res2["existing"]), ["README.md", "projects/INDEX.md"])

    def test_push_snapshot_and_index_conflict_retry(self) -> None:
        initial_index = render_projects_index(
            None,
            project="Existing App",
            slug="existing-app",
            tag="#existing",
            git_sha="1111111",
            updated="2026-12-01T00:00:00Z",
        )
        concurrent_index = render_projects_index(
            initial_index,
            project="Concurrent App",
            slug="concurrent-app",
            tag="#concurrent",
            git_sha="2222222",
            updated="2026-12-02T00:00:00Z",
        )

        transport = FakeGitHubTransport({"projects/INDEX.md": initial_index})
        transport.conflict_counts["projects/INDEX.md"] = 2
        transport.on_conflict_mutate["projects/INDEX.md"] = concurrent_index
        client = GitHubHubClient("acme/fullstack-hub", transport=transport)

        res = client.push_snapshot(
            project="New App",
            slug="new-app",
            content="# Snapshot\nReady to build.\n",
            tag="#new-app",
            git_sha="abcdef1",
        )
        self.assertEqual(res["path"], "projects/new-app/snapshot.md")
        updated_index = transport.files["projects/INDEX.md"]
        self.assertIn("| Existing App | existing-app |", updated_index)
        self.assertIn("| Concurrent App | concurrent-app |", updated_index)
        self.assertIn("| New App | new-app | #new-app | abcdef1 |", updated_index)

        # Rejects snapshot containing a secret
        leaked = "# Snap\n" + "sk-" + "live1234567890abcdefghijkl"
        with self.assertRaises(LintError):
            client.push_snapshot("New App", "new-app", leaked)

    def test_push_run_card_list_runs_and_context(self) -> None:
        transport = FakeGitHubTransport()
        client = GitHubHubClient("acme/fullstack-hub", transport=transport)
        client.push_snapshot("ML Vision", "ml-vision", "# Snapshot\nV1\n", tag="#ml")

        card1 = build_run_card("ml-vision", "run-001", {"acc": 0.81}, kind="ml")
        card1["created_at"] = "2026-12-01T10:00:00Z"
        card2 = build_run_card("ml-vision", "run-002", {"acc": 0.92}, kind="ml", gpu="L4")
        card2["created_at"] = "2026-12-02T10:00:00Z"

        client.push_run_card(card1)
        client.push_run_card(card2)

        runs = client.list_runs("ml-vision", limit=5)
        self.assertEqual([r["run_id"] for r in runs], ["run-002", "run-001"])

        # Project display title in INDEX.md is preserved while Latest Run updates
        idx = transport.files["projects/INDEX.md"]
        self.assertIn("| ML Vision | ml-vision | #ml |", idx)
        self.assertIn("| run-002 |", idx)

        ctx = client.read_project_context("ml-vision", include_runs=1)
        self.assertEqual(ctx["project"], "ml-vision")
        self.assertIn("# Snapshot", ctx["snapshot"])
        self.assertEqual(len(ctx["runs"]), 1)
        self.assertEqual(ctx["runs"][0]["run_id"], "run-002")

    def test_push_offload_packet(self) -> None:
        transport = FakeGitHubTransport()
        client = GitHubHubClient("acme/fullstack-hub", transport=transport)

        res = client.push_offload_packet(
            "demo-proj",
            "ai-studio-arch.md",
            "# Offload\nAnalyze tradeoffs.\n",
            target="ai-studio",
        )
        self.assertEqual(res["path"], "projects/demo-proj/offloads/ai-studio/ai-studio-arch.md")
        self.assertIn(res["path"], transport.files)

    def test_pull_plans_routing_validation_and_zero_data_loss_ordering(self) -> None:
        approved_plan = "---\nproject: alpha\nstatus: approved\n---\n# Alpha Plan\nShip feature.\n"
        unregistered_plan = "---\nproject: beta\nstatus: approved\n---\n# Beta Plan\nAuto route.\n"
        draft_plan = "---\nproject: alpha\nstatus: draft\n---\n# Draft\nWIP.\n"
        secret_plan = "---\nproject: alpha\nstatus: approved\n---\nKey " + "AIza" + "Sy1234567890abcdefghijklmnopqrstuv\n"

        transport = FakeGitHubTransport(
            {
                "projects/alpha/inbox/01-approved.md": approved_plan,
                "projects/alpha/inbox/02-draft.md": draft_plan,
                "projects/alpha/inbox/03-leaked.md": secret_plan,
                "projects/alpha/inbox/old/already.md": "---\nstatus: approved\n---\nOld\n",
                "projects/beta/inbox/01-beta.md": unregistered_plan,
            }
        )
        client = GitHubHubClient("acme/fullstack-hub", transport=transport)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            alpha_dir = root / "registered-alpha"
            dest_base = root / "auto-dest"
            registry = {
                "version": 1,
                "memory_mode": "markdown",
                "projects": {
                    "alpha": {
                        "project": "Alpha",
                        "slug": "alpha",
                        "tag": "#alpha",
                        "handoff_dir": str(alpha_dir),
                    }
                },
            }

            report = client.pull_plans(dest_base, registry=registry)
            self.assertEqual(len(report["pulled"]), 2)
            self.assertEqual(len(report["skipped"]), 1)
            self.assertEqual(len(report["rejected"]), 1)
            self.assertEqual(report["unmatched_projects"], [])

            # Registered alpha routed to its handoff_dir; unregistered beta auto-routed under dest_base/beta
            self.assertTrue((alpha_dir / "01-approved.md").is_file())
            self.assertTrue((dest_base / "beta" / "01-beta.md").is_file())
            self.assertFalse((alpha_dir / "03-leaked.md").exists())

            # Consumed files moved to inbox/old/ and deleted from inbox/; rejected & draft untouched
            self.assertIn("projects/alpha/inbox/old/01-approved.md", transport.files)
            self.assertNotIn("projects/alpha/inbox/01-approved.md", transport.files)
            self.assertIn("projects/alpha/inbox/02-draft.md", transport.files)
            self.assertIn("projects/alpha/inbox/03-leaked.md", transport.files)

            # Verify archive PUT strictly preceded inbox DELETE
            put_idx = transport.operations.index(("PUT", "projects/alpha/inbox/old/01-approved.md"))
            del_idx = transport.operations.index(("DELETE", "projects/alpha/inbox/01-approved.md"))
            self.assertLess(put_idx, del_idx)

    def test_pull_plans_unmatched_in_obsidian_mode_and_archive_failure_preserves_inbox(self) -> None:
        unregistered_plan = "---\nproject: gamma\nstatus: approved\n---\n# Clean Plan\nShip it.\n"
        transport = FakeGitHubTransport({"projects/gamma/inbox/plan.md": unregistered_plan})
        client = GitHubHubClient("acme/fullstack-hub", transport=transport)

        with tempfile.TemporaryDirectory() as tmp:
            registry_strict = {"version": 1, "memory_mode": "obsidian", "projects": {}}
            report = client.pull_plans(Path(tmp), registry=registry_strict)
            self.assertEqual(len(report["unmatched_projects"]), 1)
            self.assertEqual(report["pulled"], [])
            self.assertIn("projects/gamma/inbox/plan.md", transport.files)

            # Simulate archive PUT failure: inbox file MUST NOT be deleted
            transport.fail_put_prefix = "projects/gamma/inbox/old/"
            registry_md = {"version": 1, "memory_mode": "markdown", "projects": {}}
            with self.assertRaises(GitHubHubError):
                client.pull_plans(Path(tmp), registry=registry_md)
            self.assertIn("projects/gamma/inbox/plan.md", transport.files)


if __name__ == "__main__":
    unittest.main()
