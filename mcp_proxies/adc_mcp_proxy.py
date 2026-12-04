#!/usr/bin/env python3
"""Optional GCP ADC stdio-to-StreamableHTTP MCP Proxy.

Connects a local MCP stdio client (such as Antigravity) to a Google-hosted
StreamableHTTP MCP endpoint (default: ``https://notebook.googleapis.com/mcp``;
reusable for ``https://colaboratory.googleapis.com/mcp`` or other GCP MCP
endpoints via ``MCP_PROXY_ENDPOINT``).

Strict credential isolation:
- Uses ONLY Google Cloud Application Default Credentials (``google.auth.default``).
- NEVER reads, references, or touches Antigravity internal OAuth/session files.
- Normalizes timezone-naive UTC ``creds.expiry`` safely before subtraction.
- Proactively refreshes tokens under an ``asyncio.Lock`` when < 300s remain.
- Auto-reloads credentials when the ADC file ``mtime`` changes on disk
  (Windows ``%APPDATA%\\gcloud\\application_default_credentials.json`` and
  POSIX ``~/.config/gcloud/application_default_credentials.json``).
- Tracks ``Mcp-Session-Id`` headers, sends ``x-goog-user-project`` when a GCP
  quota project is available, parses both JSON and SSE responses, and performs
  a single force-refresh retry on HTTP 401.

Dependencies (``google-auth`` and ``httpx``) are imported lazily inside the
default production providers so ``ADCTokenManager`` and
``StreamableHTTPMCPProxy`` can be imported and unit-tested with pure Python
stdlib.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Protocol

DEFAULT_MCP_ENDPOINT = "https://notebook.googleapis.com/mcp"
DEFAULT_MCP_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/cloud-platform",
)
DEFAULT_REFRESH_MARGIN_SECONDS = 300.0
DEFAULT_HTTP_TIMEOUT_SECONDS = 120.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(dt: datetime | None) -> datetime | None:
    """Normalize naive UTC or aware datetimes to timezone-aware UTC.

    ``google-auth`` stores ``Credentials.expiry`` as a naive UTC ``datetime``
    in many versions; comparing it directly with ``datetime.now(timezone.utc)``
    raises ``TypeError``.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_adc_file_path(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    home: Path | None = None,
) -> Path:
    """Return the platform-appropriate GCP ADC credentials file path."""
    env_map = os.environ if env is None else env
    explicit = env_map.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if explicit:
        return Path(explicit).expanduser()

    plat = sys.platform if platform is None else platform
    user_home = Path.home() if home is None else home

    if plat.startswith("win"):
        appdata = env_map.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "gcloud" / "application_default_credentials.json"
        return (
            user_home
            / "AppData"
            / "Roaming"
            / "gcloud"
            / "application_default_credentials.json"
        )

    return user_home / ".config" / "gcloud" / "application_default_credentials.json"


def _parse_scopes(raw: str | None) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return DEFAULT_MCP_SCOPES
    parts = [p.strip() for p in raw.replace(",", " ").split() if p.strip()]
    return tuple(parts) if parts else DEFAULT_MCP_SCOPES


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


@dataclass
class HTTPResponse:
    """Minimal transport-agnostic HTTP response representation."""

    status_code: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    @property
    def content_type(self) -> str:
        return (_get_header_ci(self.headers, "content-type") or "").lower()


class AsyncHTTPTransport(Protocol):
    """Protocol for injectable async HTTP transports (httpx or test fakes)."""

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        content: bytes,
        timeout: float,
    ) -> HTTPResponse: ...

    async def aclose(self) -> None: ...


class HttpxAsyncTransport:
    """Default production transport backed by ``httpx.AsyncClient``."""

    def __init__(self, timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS) -> None:
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - exercised in venv only
            raise RuntimeError(
                "httpx is not installed. Run `python fullstack.py enable-mcp` "
                "to create the isolated MCP venv with google-auth and httpx."
            ) from exc
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=30.0),
            follow_redirects=True,
        )

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        content: bytes,
        timeout: float,
    ) -> HTTPResponse:
        resp = await self._client.post(
            url,
            headers=dict(headers),
            content=content,
            timeout=timeout,
        )
        return HTTPResponse(
            status_code=resp.status_code,
            headers={k: v for k, v in resp.headers.items()},
            body=resp.content,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _default_adc_loader(scopes: tuple[str, ...]) -> tuple[Any, str | None]:
    """Load credentials strictly via ``google.auth.default()``."""
    try:
        import google.auth  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised in venv only
        raise RuntimeError(
            "google-auth is not installed. Run `python fullstack.py enable-mcp` "
            "to create the isolated MCP venv."
        ) from exc
    creds, project = google.auth.default(scopes=list(scopes))
    return creds, project


def _default_google_request_factory() -> Any:
    try:
        from google.auth.transport.requests import Request  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised in venv only
        raise RuntimeError(
            "google-auth transport is unavailable. Run `python fullstack.py enable-mcp`."
        ) from exc
    return Request()


class ADCTokenManager:
    """Thread/async-safe GCP ADC bearer token manager.

    Features:
    - Strictly loads credentials via ``google.auth.default()`` (or an injected
      loader for unit tests).
    - Proactively refreshes tokens under ``asyncio.Lock`` when fewer than
      ``refresh_margin_seconds`` (default 300s) remain before ``creds.expiry``.
    - Handles timezone-naive UTC ``creds.expiry`` safely via ``_normalize_utc``.
    - Watches the ADC file ``mtime`` on disk and reloads credentials cleanly if
      the user re-authenticates via ``gcloud auth application-default login``.
    """

    def __init__(
        self,
        *,
        scopes: tuple[str, ...] = DEFAULT_MCP_SCOPES,
        gcp_project: str | None = None,
        adc_path: Path | None = None,
        refresh_margin_seconds: float = DEFAULT_REFRESH_MARGIN_SECONDS,
        credentials_loader: Callable[[tuple[str, ...]], tuple[Any, str | None]]
        | None = None,
        request_factory: Callable[[], Any] | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.scopes = tuple(scopes) if scopes else DEFAULT_MCP_SCOPES
        self.gcp_project = gcp_project.strip() if gcp_project and gcp_project.strip() else None
        self.adc_path = adc_path if adc_path is not None else resolve_adc_file_path()
        self.refresh_margin_seconds = float(refresh_margin_seconds)
        self._credentials_loader = credentials_loader or _default_adc_loader
        self._request_factory = request_factory or _default_google_request_factory
        self._clock = clock

        self._lock = asyncio.Lock()
        self._creds: Any = None
        self._detected_project: str | None = None
        self._last_adc_mtime: float | None = None
        self._reload_count: int = 0
        self._refresh_count: int = 0

    @property
    def reload_count(self) -> int:
        return self._reload_count

    @property
    def refresh_count(self) -> int:
        return self._refresh_count

    def _stat_adc_mtime(self) -> float | None:
        try:
            if self.adc_path and self.adc_path.exists():
                return self.adc_path.stat().st_mtime
        except OSError:
            return None
        return None

    def _needs_refresh(self, creds: Any, now: datetime) -> bool:
        token = getattr(creds, "token", None)
        if not token:
            return True

        expiry = _normalize_utc(getattr(creds, "expiry", None))
        if expiry is not None:
            remaining = (expiry - now).total_seconds()
            if remaining < self.refresh_margin_seconds:
                return True

        valid = getattr(creds, "valid", None)
        if valid is False:
            return True

        return False

    def _refresh_sync(self, creds: Any) -> None:
        request = self._request_factory()
        creds.refresh(request)

    def _resolve_quota_project(self, creds: Any) -> str | None:
        if self.gcp_project:
            return self.gcp_project
        quota_proj = getattr(creds, "quota_project_id", None)
        if isinstance(quota_proj, str) and quota_proj.strip():
            return quota_proj.strip()
        if self._detected_project and self._detected_project.strip():
            return self._detected_project.strip()
        return None

    async def get_token(self, *, force_refresh: bool = False) -> tuple[str, str | None]:
        """Return ``(bearer_token, quota_project)``, reloading/refreshing as needed."""
        async with self._lock:
            current_mtime = self._stat_adc_mtime()
            mtime_changed = (
                self._creds is not None
                and current_mtime is not None
                and self._last_adc_mtime is not None
                and current_mtime != self._last_adc_mtime
            )

            if self._creds is None or mtime_changed:
                creds, detected_project = await asyncio.to_thread(
                    self._credentials_loader, self.scopes
                )
                self._creds = creds
                self._detected_project = detected_project
                self._last_adc_mtime = current_mtime
                self._reload_count += 1

            now = _normalize_utc(self._clock()) or _utcnow()
            if force_refresh or self._needs_refresh(self._creds, now):
                await asyncio.to_thread(self._refresh_sync, self._creds)
                self._refresh_count += 1

            token = getattr(self._creds, "token", None)
            if not token:
                raise RuntimeError(
                    "GCP ADC credentials did not yield a valid access token. "
                    "Re-run `gcloud auth application-default login`."
                )

            return str(token), self._resolve_quota_project(self._creds)


def parse_sse_json_messages(payload: str) -> list[dict[str, Any]]:
    """Parse Server-Sent Events (SSE) text into JSON-RPC message dicts."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        raw = "\n".join(data_lines).strip()
        data_lines.clear()
        if not raw or raw == "[DONE]":
            return
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    messages.append(item)
        elif isinstance(parsed, dict):
            messages.append(parsed)

    for line in payload.splitlines():
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            # SSE comment / keepalive
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
        # Ignore event:, id:, retry: metadata lines

    _flush()
    return messages


def _make_jsonrpc_error(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": error}


class StreamableHTTPMCPProxy:
    """Async MCP stdio <-> StreamableHTTP bridge backed by ``ADCTokenManager``."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_MCP_ENDPOINT,
        token_manager: ADCTokenManager,
        transport: AsyncHTTPTransport | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        debug: bool = False,
        stderr: Any = None,
    ) -> None:
        self.endpoint = endpoint.strip()
        self.token_manager = token_manager
        self._transport = transport
        self._owns_transport = transport is None
        self.timeout = float(timeout)
        self.debug = debug
        self._stderr = stderr if stderr is not None else sys.stderr
        self.session_id: str | None = None

    def _log(self, msg: str) -> None:
        if self.debug:
            self._stderr.write(f"[adc-mcp-proxy] {msg}\n")
            self._stderr.flush()

    def _ensure_transport(self) -> AsyncHTTPTransport:
        if self._transport is None:
            self._transport = HttpxAsyncTransport(timeout=self.timeout)
            self._owns_transport = True
        return self._transport

    async def aclose(self) -> None:
        if self._transport is not None and self._owns_transport:
            await self._transport.aclose()

    def _build_headers(self, token: str, quota_project: str | None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if quota_project:
            headers["x-goog-user-project"] = quota_project
        return headers

    def _update_session_id(self, response_headers: Mapping[str, str]) -> None:
        sid = _get_header_ci(response_headers, "Mcp-Session-Id")
        if sid and sid.strip():
            self.session_id = sid.strip()

    async def forward_message(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        """Forward one JSON-RPC message to StreamableHTTP and return response messages."""
        transport = self._ensure_transport()
        payload_bytes = json.dumps(message, separators=(",", ":")).encode("utf-8")
        has_id = "id" in message and message.get("id") is not None
        req_id = message.get("id")

        try:
            token, quota_project = await self.token_manager.get_token(force_refresh=False)
        except Exception as exc:
            self._log(f"ADC token acquisition failed: {exc}")
            if has_id:
                return [_make_jsonrpc_error(req_id, -32001, f"ADC authentication failed: {exc}")]
            return []

        headers = self._build_headers(token, quota_project)
        response = await transport.post(
            self.endpoint,
            headers=headers,
            content=payload_bytes,
            timeout=self.timeout,
        )
        self._update_session_id(response.headers)

        # Single force-refresh retry on HTTP 401
        if response.status_code == 401:
            self._log("Received HTTP 401; forcing ADC token refresh and retrying once.")
            try:
                token, quota_project = await self.token_manager.get_token(force_refresh=True)
            except Exception as exc:
                self._log(f"ADC token force-refresh failed: {exc}")
                if has_id:
                    return [
                        _make_jsonrpc_error(
                            req_id,
                            -32001,
                            f"ADC token refresh failed after HTTP 401: {exc}",
                        )
                    ]
                return []

            headers = self._build_headers(token, quota_project)
            response = await transport.post(
                self.endpoint,
                headers=headers,
                content=payload_bytes,
                timeout=self.timeout,
            )
            self._update_session_id(response.headers)

        if response.status_code in (202, 204):
            return []

        if response.status_code < 200 or response.status_code >= 300:
            snippet = response.text[:500]
            self._log(f"Upstream HTTP {response.status_code}: {snippet}")
            if has_id:
                return [
                    _make_jsonrpc_error(
                        req_id,
                        -32000,
                        f"Upstream MCP server returned HTTP {response.status_code}",
                        data={"status": response.status_code, "body": snippet},
                    )
                ]
            return []

        text = response.text.strip()
        if not text:
            return []

        if "text/event-stream" in response.content_type or text.startswith("data:") or text.startswith("event:"):
            try:
                return parse_sse_json_messages(response.text)
            except json.JSONDecodeError as exc:
                if has_id:
                    return [
                        _make_jsonrpc_error(
                            req_id, -32700, f"Malformed SSE JSON from upstream: {exc}"
                        )
                    ]
                return []

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            if has_id:
                return [
                    _make_jsonrpc_error(
                        req_id, -32700, f"Malformed JSON from upstream: {exc}"
                    )
                ]
            return []

        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            return [parsed]
        return []

    async def process_line(self, raw_line: str) -> list[dict[str, Any]]:
        """Parse one newline-delimited JSON-RPC line and return response messages."""
        stripped = raw_line.strip()
        if not stripped:
            return []
        try:
            message = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return [_make_jsonrpc_error(None, -32700, f"Parse error: {exc}")]

        if not isinstance(message, dict):
            return [
                _make_jsonrpc_error(
                    None, -32600, "Invalid Request: expected JSON object."
                )
            ]
        return await self.forward_message(message)

    async def run_stdio(
        self,
        *,
        stdin: Any = None,
        stdout: Any = None,
    ) -> None:
        """Run the newline-delimited JSON-RPC stdio proxy loop."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout

        try:
            while True:
                line = await asyncio.to_thread(in_stream.readline)
                if not line:
                    break
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                responses = await self.process_line(line)
                for resp in responses:
                    serialized = json.dumps(resp, ensure_ascii=False, separators=(",", ":"))
                    out_stream.write(serialized + "\n")
                    out_stream.flush()
        finally:
            await self.aclose()


def build_proxy_from_env(
    *,
    endpoint: str | None = None,
    scopes: str | None = None,
    gcp_project: str | None = None,
    timeout: float | None = None,
    refresh_margin: float | None = None,
    debug: bool | None = None,
) -> StreamableHTTPMCPProxy:
    """Construct a configured proxy from explicit args or ``MCP_PROXY_*`` env vars."""
    resolved_endpoint = (
        endpoint
        or os.environ.get("MCP_PROXY_ENDPOINT")
        or DEFAULT_MCP_ENDPOINT
    ).strip()
    resolved_scopes = _parse_scopes(
        scopes if scopes is not None else os.environ.get("MCP_PROXY_SCOPES")
    )
    resolved_project = (
        gcp_project
        if gcp_project is not None
        else (
            os.environ.get("MCP_PROXY_GCP_PROJECT")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCLOUD_PROJECT")
        )
    )
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.environ.get("MCP_PROXY_TIMEOUT", str(DEFAULT_HTTP_TIMEOUT_SECONDS)))
    )
    resolved_margin = (
        refresh_margin
        if refresh_margin is not None
        else float(
            os.environ.get(
                "MCP_PROXY_REFRESH_MARGIN", str(DEFAULT_REFRESH_MARGIN_SECONDS)
            )
        )
    )
    resolved_debug = (
        debug
        if debug is not None
        else os.environ.get("MCP_PROXY_DEBUG", "").strip().lower() in {"1", "true", "yes"}
    )

    token_manager = ADCTokenManager(
        scopes=resolved_scopes,
        gcp_project=resolved_project,
        refresh_margin_seconds=resolved_margin,
    )
    return StreamableHTTPMCPProxy(
        endpoint=resolved_endpoint,
        token_manager=token_manager,
        timeout=resolved_timeout,
        debug=resolved_debug,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GCP ADC stdio-to-StreamableHTTP MCP proxy."
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help=f"Upstream StreamableHTTP MCP endpoint (default: {DEFAULT_MCP_ENDPOINT} or MCP_PROXY_ENDPOINT).",
    )
    parser.add_argument(
        "--scopes",
        default=None,
        help="Comma/space-separated OAuth scopes for GCP ADC.",
    )
    parser.add_argument(
        "--gcp-project",
        default=None,
        help="Optional GCP quota project for x-goog-user-project header.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP request timeout in seconds.",
    )
    parser.add_argument(
        "--refresh-margin",
        type=float,
        default=None,
        help="Proactive token refresh margin in seconds (default: 300).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=None,
        help="Emit diagnostic logs to stderr (tokens are never logged).",
    )
    args = parser.parse_args(argv)

    proxy = build_proxy_from_env(
        endpoint=args.endpoint,
        scopes=args.scopes,
        gcp_project=args.gcp_project,
        timeout=args.timeout,
        refresh_margin=args.refresh_margin,
        debug=args.debug,
    )

    try:
        asyncio.run(proxy.run_stdio())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
