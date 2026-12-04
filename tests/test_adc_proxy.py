"""Unit tests for mcp_proxies.adc_mcp_proxy and mcp_proxies.setup_adc_venv.

Runs with 100% pure Python stdlib — does NOT require google-auth or httpx to be
installed in the host Python environment.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from mcp_proxies import adc_mcp_proxy, setup_adc_venv
from mcp_proxies.adc_mcp_proxy import (
    ADCTokenManager,
    HTTPResponse,
    StreamableHTTPMCPProxy,
    _normalize_utc,
    build_proxy_from_env,
    parse_sse_json_messages,
    resolve_adc_file_path,
)


class _FakeCredentials:
    def __init__(
        self,
        *,
        token: str | None = "tok-initial",
        expiry: datetime | None = None,
        valid: bool = True,
        quota_project_id: str | None = None,
        token_prefix: str = "tok-refreshed",
    ) -> None:
        self.token = token
        self.expiry = expiry
        self.valid = valid
        self.quota_project_id = quota_project_id
        self.token_prefix = token_prefix
        self.refresh_calls = 0

    def refresh(self, request: object) -> None:
        self.refresh_calls += 1
        self.token = f"{self.token_prefix}-{self.refresh_calls}"
        # Intentionally store naive UTC datetime just like google-auth does!
        self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
        self.valid = True


class _FakeAsyncTransport:
    def __init__(self, responses: list[HTTPResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.closed = False

    async def post(self, url, *, headers, content, timeout):
        self.requests.append(
            {
                "url": url,
                "headers": dict(headers),
                "content": content,
                "timeout": timeout,
            }
        )
        if not self._responses:
            raise AssertionError("Unexpected extra HTTP request in test transport")
        return self._responses.pop(0)

    async def aclose(self) -> None:
        self.closed = True


class ADCTokenManagerTests(unittest.TestCase):
    def test_strict_adc_isolation_no_antigravity_auth_references(self) -> None:
        src = Path(adc_mcp_proxy.__file__).read_text(encoding="utf-8")
        self.assertIn("google.auth.default", src)
        self.assertNotIn("oauth_creds.json", src)
        self.assertNotIn("antigravity_auth", src)

    def test_normalize_utc_handles_naive_and_aware_datetimes(self) -> None:
        self.assertIsNone(_normalize_utc(None))
        naive = datetime(2026, 6, 1, 12, 0, 0)
        aware = _normalize_utc(naive)
        assert aware is not None
        self.assertEqual(aware.tzinfo, timezone.utc)

        plus_two = datetime(2026, 6, 1, 14, 0, 0, tzinfo=timezone(timedelta(hours=2)))
        converted = _normalize_utc(plus_two)
        assert converted is not None
        self.assertEqual(converted, datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))

    def test_resolve_adc_file_path_windows_posix_and_override(self) -> None:
        override = resolve_adc_file_path(
            env={"GOOGLE_APPLICATION_CREDENTIALS": "/custom/adc.json"},
            platform="win32",
        )
        self.assertEqual(override, Path("/custom/adc.json"))

        win_path = resolve_adc_file_path(
            env={"APPDATA": r"C:\Users\demo\AppData\Roaming"},
            platform="win32",
        )
        self.assertTrue(
            str(win_path).replace("/", "\\").endswith(r"gcloud\application_default_credentials.json")
        )

        posix_path = resolve_adc_file_path(
            env={},
            platform="linux",
            home=Path("/home/demo"),
        )
        self.assertEqual(
            posix_path,
            Path("/home/demo/.config/gcloud/application_default_credentials.json"),
        )

    def test_proactive_refresh_with_naive_utc_expiry_and_lock(self) -> None:
        now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        clock_box = {"now": now}

        # Naive UTC expiry 600s in the future -> should NOT refresh initially
        fake_creds = _FakeCredentials(
            token="tok-fresh",
            expiry=(now + timedelta(seconds=600)).replace(tzinfo=None),
            quota_project_id="my-quota-proj",
        )
        load_calls = {"n": 0}

        def _loader(scopes):
            load_calls["n"] += 1
            return fake_creds, "detected-proj"

        mgr = ADCTokenManager(
            adc_path=Path("/nonexistent/adc.json"),
            refresh_margin_seconds=300.0,
            credentials_loader=_loader,
            request_factory=lambda: object(),
            clock=lambda: clock_box["now"],
        )

        async def _run() -> None:
            # 10 concurrent calls should only load once and refresh 0 times
            results = await asyncio.gather(*(mgr.get_token() for _ in range(10)))
            for tok, proj in results:
                self.assertEqual(tok, "tok-fresh")
                self.assertEqual(proj, "my-quota-proj")
            self.assertEqual(load_calls["n"], 1)
            self.assertEqual(fake_creds.refresh_calls, 0)

            # Advance clock so < 300s remain (200s remaining) -> proactive refresh!
            clock_box["now"] = now + timedelta(seconds=400)
            results2 = await asyncio.gather(*(mgr.get_token() for _ in range(5)))
            for tok, proj in results2:
                self.assertEqual(tok, "tok-refreshed-1")
                self.assertEqual(proj, "my-quota-proj")
            self.assertEqual(fake_creds.refresh_calls, 1)

        asyncio.run(_run())

    def test_disk_mtime_change_triggers_adc_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adc_file = Path(tmp) / "application_default_credentials.json"
            adc_file.write_text('{"v": 1}', encoding="utf-8")
            os.utime(adc_file, (1_700_000_000, 1_700_000_000))

            now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
            version = {"n": 0}

            def _loader(scopes):
                version["n"] += 1
                creds = _FakeCredentials(
                    token=f"tok-v{version['n']}",
                    expiry=(now + timedelta(hours=1)).replace(tzinfo=None),
                )
                return creds, f"proj-v{version['n']}"

            mgr = ADCTokenManager(
                adc_path=adc_file,
                credentials_loader=_loader,
                request_factory=lambda: object(),
                clock=lambda: now,
            )

            async def _run() -> None:
                tok1, proj1 = await mgr.get_token()
                self.assertEqual((tok1, proj1), ("tok-v1", "proj-v1"))
                self.assertEqual(mgr.reload_count, 1)

                # Same mtime -> cached
                tok1b, _ = await mgr.get_token()
                self.assertEqual(tok1b, "tok-v1")
                self.assertEqual(mgr.reload_count, 1)

                # Simulate `gcloud auth application-default login` updating mtime
                adc_file.write_text('{"v": 2}', encoding="utf-8")
                os.utime(adc_file, (1_700_000_500, 1_700_000_500))

                tok2, proj2 = await mgr.get_token()
                self.assertEqual((tok2, proj2), ("tok-v2", "proj-v2"))
                self.assertEqual(mgr.reload_count, 2)

            asyncio.run(_run())


class StreamableHTTPMCPProxyTests(unittest.TestCase):
    def test_parse_sse_json_messages(self) -> None:
        sse = (
            ": keepalive comment\n"
            "event: message\n"
            "id: 1\n"
            'data: {"jsonrpc":"2.0","id":1,\n'
            'data: "result":{"ok":true}}\n'
            "\n"
            'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"p":50}}\n'
            "\n"
            "data: [DONE]\n"
            "\n"
        )
        msgs = parse_sse_json_messages(sse)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["id"], 1)
        self.assertTrue(msgs[0]["result"]["ok"])
        self.assertEqual(msgs[1]["method"], "notifications/progress")

    def test_session_id_tracking_quota_project_and_sse_and_401_single_retry(self) -> None:
        now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        creds = _FakeCredentials(
            token="tok-stale",
            expiry=(now + timedelta(hours=1)).replace(tzinfo=None),
            quota_project_id="quota-123",
        )
        mgr = ADCTokenManager(
            adc_path=Path("/nonexistent/adc.json"),
            credentials_loader=lambda scopes: (creds, None),
            request_factory=lambda: object(),
            clock=lambda: now,
        )

        transport = _FakeAsyncTransport(
            [
                # 1st call: HTTP 401 -> forces single refresh retry
                HTTPResponse(401, {}, b"Unauthorized"),
                # 2nd call (retry): 200 JSON + Mcp-Session-Id header
                HTTPResponse(
                    200,
                    {
                        "Content-Type": "application/json",
                        "mcp-session-id": "sess-abc-99",
                    },
                    json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"server": "ok"}}).encode(
                        "utf-8"
                    ),
                ),
                # 3rd call (notification): 202 Accepted -> no output
                HTTPResponse(202, {}, b""),
                # 4th call (tool call): 200 text/event-stream SSE
                HTTPResponse(
                    200,
                    {"Content-Type": "text/event-stream"},
                    b'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"items":[1,2]}}\n\n',
                ),
            ]
        )

        proxy = StreamableHTTPMCPProxy(
            endpoint="https://notebook.googleapis.com/mcp",
            token_manager=mgr,
            transport=transport,
        )

        stdin_lines = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                "{not valid json",
            ]
        ) + "\n"
        stdin = io.StringIO(stdin_lines)
        stdout = io.StringIO()

        asyncio.run(proxy.run_stdio(stdin=stdin, stdout=stdout))

        out_msgs = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(out_msgs), 3)
        self.assertEqual(out_msgs[0]["id"], 1)
        self.assertEqual(out_msgs[0]["result"]["server"], "ok")
        self.assertEqual(out_msgs[1]["id"], 2)
        self.assertEqual(out_msgs[1]["result"]["items"], [1, 2])
        self.assertEqual(out_msgs[2]["error"]["code"], -32700)

        # Verify headers on each outbound HTTP request
        self.assertEqual(len(transport.requests), 4)
        self.assertEqual(transport.requests[0]["headers"]["Authorization"], "Bearer tok-stale")
        self.assertEqual(transport.requests[0]["headers"]["x-goog-user-project"], "quota-123")
        self.assertNotIn("Mcp-Session-Id", transport.requests[0]["headers"])

        # After 401 refresh retry
        self.assertEqual(
            transport.requests[1]["headers"]["Authorization"], "Bearer tok-refreshed-1"
        )
        self.assertEqual(creds.refresh_calls, 1)

        # Subsequent calls carry tracked Mcp-Session-Id
        self.assertEqual(transport.requests[2]["headers"]["Mcp-Session-Id"], "sess-abc-99")
        self.assertEqual(transport.requests[3]["headers"]["Mcp-Session-Id"], "sess-abc-99")

    def test_401_does_not_infinite_loop(self) -> None:
        now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        creds = _FakeCredentials(
            token="tok-1",
            expiry=(now + timedelta(hours=1)).replace(tzinfo=None),
        )
        mgr = ADCTokenManager(
            adc_path=Path("/nonexistent/adc.json"),
            credentials_loader=lambda scopes: (creds, None),
            request_factory=lambda: object(),
            clock=lambda: now,
        )
        transport = _FakeAsyncTransport(
            [
                HTTPResponse(401, {}, b"Unauthorized 1"),
                HTTPResponse(401, {}, b"Unauthorized 2"),
            ]
        )
        proxy = StreamableHTTPMCPProxy(token_manager=mgr, transport=transport)
        responses = asyncio.run(
            proxy.forward_message({"jsonrpc": "2.0", "id": 7, "method": "tools/list"})
        )
        self.assertEqual(len(transport.requests), 2)
        self.assertEqual(creds.refresh_calls, 1)
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0]["id"], 7)
        self.assertEqual(responses[0]["error"]["code"], -32000)

    def test_build_proxy_from_env_supports_colab_endpoint(self) -> None:
        prev = os.environ.copy()
        try:
            os.environ["MCP_PROXY_ENDPOINT"] = "https://colaboratory.googleapis.com/mcp"
            os.environ["MCP_PROXY_GCP_PROJECT"] = "colab-proj"
            proxy = build_proxy_from_env()
            self.assertEqual(proxy.endpoint, "https://colaboratory.googleapis.com/mcp")
            self.assertEqual(proxy.token_manager.gcp_project, "colab-proj")
        finally:
            os.environ.clear()
            os.environ.update(prev)


class SetupAdcVenvTests(unittest.TestCase):
    def test_render_mcp_config_handles_windows_backslashes_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = Path(tmp)
            tpl = plugin_dir / "mcp_config.template.json"
            tpl.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "notebook-adc": {
                                "command": "{{VENV_PYTHON}}",
                                "args": ["{{PROXY_SCRIPT}}"],
                                "env": {
                                    "MCP_PROXY_ENDPOINT": "https://notebook.googleapis.com/mcp",
                                    "MCP_PROXY_GCP_PROJECT": "{{GCP_PROJECT}}",
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            win_python = Path(r"C:\Users\demo\.gemini\fullstack\mcp_venv\Scripts\python.exe")
            win_script = Path(r"C:\Users\demo\plugins\gemini-fullstack\mcp_proxies\adc_mcp_proxy.py")

            rendered = setup_adc_venv.render_mcp_config(
                plugin_dir=plugin_dir,
                venv_python=win_python,
                proxy_script=win_script,
                gcp_project="my-gcp-project",
            )
            # Round-trip JSON must succeed cleanly with Windows paths
            roundtrip = json.loads(json.dumps(rendered))
            srv = roundtrip["mcpServers"]["notebook-adc"]
            self.assertEqual(srv["command"], str(win_python))
            self.assertEqual(srv["args"], [str(win_script)])
            self.assertEqual(srv["env"]["MCP_PROXY_GCP_PROJECT"], "my-gcp-project")

    def test_setup_dry_run_and_missing_adc_block_and_force_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plugin_dir = tmp_path / "plugin"
            plugin_dir.mkdir()
            venv_dir = tmp_path / "mcp_venv"
            fake_env = {
                "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "missing_adc.json"),
                "GEMINI_FULLSTACK_HOME": str(tmp_path),
            }

            # Dry run makes no files
            dry = setup_adc_venv.setup_adc_mcp(
                plugin_dir=plugin_dir,
                venv_dir=venv_dir,
                dry_run=True,
                env=fake_env,
                which_fn=lambda name: None,
            )
            self.assertEqual(dry["status"], "dry_run")
            self.assertFalse((plugin_dir / "mcp_config.json").exists())
            self.assertFalse(venv_dir.exists())

            # Non-dry-run without ADC file blocks cleanly
            blocked = setup_adc_venv.setup_adc_mcp(
                plugin_dir=plugin_dir,
                venv_dir=venv_dir,
                dry_run=False,
                force=False,
                env=fake_env,
                which_fn=lambda name: "/usr/bin/gcloud",
            )
            self.assertEqual(blocked["status"], "blocked")
            self.assertFalse((plugin_dir / "mcp_config.json").exists())

            # Pre-create fake venv python & skip_install + force -> writes valid mcp_config.json
            fake_py = setup_adc_venv.venv_python_path(venv_dir)
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("", encoding="utf-8")

            ok = setup_adc_venv.setup_adc_mcp(
                plugin_dir=plugin_dir,
                venv_dir=venv_dir,
                gcp_project="demo-gcp",
                dry_run=False,
                force=True,
                skip_install=True,
                env=fake_env,
                which_fn=lambda name: "/usr/bin/gcloud",
            )
            self.assertEqual(ok["status"], "ok")
            self.assertTrue(ok["config_written"])
            cfg_file = plugin_dir / "mcp_config.json"
            self.assertTrue(cfg_file.is_file())
            parsed = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertIn("gemini-notebook-adc", parsed["mcpServers"])
            self.assertIn("colab-adc", parsed["mcpServers"])


if __name__ == "__main__":
    unittest.main()
