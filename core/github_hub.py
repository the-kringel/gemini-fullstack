"""GitHub private hub client for snapshots, inbox plans, Run Cards, and offloads."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from core.config import load_settings
from core.linter import (
    LintError,
    parse_frontmatter,
    validate_plan_content,
    validate_slug,
    validate_snapshot_content,
)
from core.run_cards import run_card_filename, validate_run_card

TransportFn = Callable[
    [str, str, dict[str, str], bytes | None],
    tuple[int, dict[str, str], bytes],
]

_MAX_CONCURRENCY_RETRIES = 3
_DEFAULT_TIMEOUT_SEC = 30

_HUB_README_TEMPLATE = """# Gemini Full-Stack Hub

Private synchronization hub for cross-surface planning, project snapshots,
AI Studio / Notebook offload packets, and structured Run Cards.

## Layout

- `projects/INDEX.md` — cross-project status index
- `projects/<slug>/snapshot.md` — compact project snapshot (`<= 16 KiB`)
- `projects/<slug>/inbox/` — pending plans awaiting local pull
- `projects/<slug>/inbox/old/` — archived consumed plans (never overwritten)
- `projects/<slug>/runs/` — structured Run Card JSON records
- `projects/<slug>/offloads/<target>/` — staged offload packets
"""

_EMPTY_INDEX_TEMPLATE = """# Gemini Full-Stack Projects Index

| Project | Slug | Tag | Git SHA | Updated | Latest Run |
| --- | --- | --- | --- | --- | --- |
"""


class GitHubHubError(RuntimeError):
    """Raised when a GitHub Hub API or authentication operation fails."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _extract_origin(url: str) -> tuple[str, str, int]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, host, port


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTPRedirectHandler that strips Authorization headers on cross-origin redirects."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved_new = urllib.parse.urljoin(req.full_url, newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and _extract_origin(req.full_url) != _extract_origin(resolved_new):
            for header_dict in (new_req.headers, new_req.unredirected_hdrs):
                to_remove = [k for k in header_dict if k.lower() == "authorization"]
                for key in to_remove:
                    del header_dict[key]
        return new_req


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url=url, data=body, headers=dict(headers), method=method)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(req, timeout=_DEFAULT_TIMEOUT_SEC) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            resp_headers = dict(resp.headers.items())
            return int(status), resp_headers, resp.read()
    except urllib.error.HTTPError as err:
        resp_headers = dict(err.headers.items()) if err.headers is not None else {}
        try:
            err_body = err.read()
        except OSError:
            err_body = b""
        return int(err.code), resp_headers, err_body
    except urllib.error.URLError as err:
        raise GitHubHubError(f"GitHub API request failed for {method} {url}: {err.reason}") from err


def resolve_github_token(explicit: str | None = None) -> str:
    """Resolve a GitHub token from explicit arg, GITHUB_TOKEN, GH_TOKEN, or `gh auth token`."""
    if explicit is not None and explicit.strip():
        return explicit.strip()

    for env_key in ("GITHUB_TOKEN", "GH_TOKEN"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return env_val

    try:
        completed = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return completed.stdout.strip()
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        pass

    raise GitHubHubError(
        "No GitHub token found. Set GITHUB_TOKEN / GH_TOKEN, pass --token, or sign in via `gh auth login`."
    )


def _validate_repo_name(repo: str) -> str:
    if not isinstance(repo, str) or not repo.strip():
        raise ValueError("repo must be in 'owner/name' format")
    cleaned = repo.strip()
    parts = cleaned.split("/")
    if len(parts) != 2 or not all(parts) or any(".." in p or any(c.isspace() for c in p) for p in parts):
        raise ValueError(f"Invalid GitHub repo identifier (expected 'owner/name'): {repo!r}")
    return cleaned


def _validate_rel_path(rel_path: str) -> str:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("rel_path must be a non-empty relative path")
    normalized = rel_path.strip().replace("\\", "/")
    if normalized.startswith("/"):
        raise ValueError(f"rel_path must be relative, not absolute: {rel_path!r}")
    parts = PurePosixPath(normalized).parts
    if not parts or any(part in {"..", "."} for part in parts):
        raise ValueError(f"Unsafe rel_path: {rel_path!r}")
    return "/".join(parts)


def _sanitize_cell(value: str | None, fallback: str = "-") -> str:
    if value is None:
        return fallback
    cleaned = " ".join(str(value).splitlines()).strip()
    if not cleaned:
        return fallback
    return cleaned.replace("|", "\\|")


def _parse_index_rows(existing: str | None) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not existing:
        return rows
    for raw_line in existing.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 6:
            continue
        if cells[0].lower() == "project" or all(set(c) <= {"-", ":"} for c in cells[:6]):
            continue
        slug = cells[1]
        if not slug or slug == "-":
            continue
        rows[slug] = {
            "project": cells[0],
            "slug": slug,
            "tag": cells[2],
            "git_sha": cells[3],
            "updated": cells[4],
            "latest_run": cells[5],
        }
    return rows


def render_projects_index(
    existing: str | None,
    *,
    project: str,
    slug: str,
    tag: str,
    git_sha: str | None,
    updated: str,
    latest_run: str | None = None,
) -> str:
    """Create or update the Markdown projects index table in projects/INDEX.md."""
    validate_slug(slug, field_name="slug")
    rows = _parse_index_rows(existing)
    prev = rows.get(slug, {})

    resolved_project = _sanitize_cell(project, fallback=prev.get("project", slug))
    resolved_tag = _sanitize_cell(tag, fallback="-")
    if resolved_tag == "-" and prev.get("tag") and prev["tag"] != "-":
        resolved_tag = prev["tag"]

    if git_sha is not None and str(git_sha).strip():
        resolved_sha = _sanitize_cell(git_sha)
    else:
        resolved_sha = prev.get("git_sha", "-")

    if latest_run is not None and str(latest_run).strip():
        resolved_run = _sanitize_cell(latest_run)
    else:
        resolved_run = prev.get("latest_run", "-")

    rows[slug] = {
        "project": resolved_project,
        "slug": slug,
        "tag": resolved_tag,
        "git_sha": resolved_sha,
        "updated": _sanitize_cell(updated, fallback=_utc_now_iso()),
        "latest_run": resolved_run,
    }

    lines = [
        "# Gemini Full-Stack Projects Index",
        "",
        "| Project | Slug | Tag | Git SHA | Updated | Latest Run |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row_slug in sorted(rows.keys()):
        row = rows[row_slug]
        lines.append(
            f"| {row['project']} | {row['slug']} | {row['tag']} "
            f"| {row['git_sha']} | {row['updated']} | {row['latest_run']} |"
        )
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _non_colliding_local_path(target_dir: Path, filename: str) -> Path:
    candidate = target_dir / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    stamped = target_dir / f"{stem} ({stamp}){suffix}"
    if not stamped.exists():
        return stamped
    counter = 2
    while True:
        numbered = target_dir / f"{stem} ({stamp}-{counter}){suffix}"
        if not numbered.exists():
            return numbered
        counter += 1


def _non_colliding_remote_archive_path(
    slug: str,
    filename: str,
    existing_paths: set[str],
) -> str:
    base = f"projects/{slug}/inbox/old/{filename}"
    if base not in existing_paths:
        return base
    posix = PurePosixPath(filename)
    stem = posix.stem
    suffix = posix.suffix
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    candidate = f"projects/{slug}/inbox/old/{stem}-{stamp}{suffix}"
    if candidate not in existing_paths:
        return candidate
    counter = 2
    while True:
        numbered = f"projects/{slug}/inbox/old/{stem}-{stamp}-{counter}{suffix}"
        if numbered not in existing_paths:
            return numbered
        counter += 1


class GitHubHubClient:
    """REST client for the private Gemini Full-Stack GitHub hub repository."""

    def __init__(
        self,
        repo: str,
        *,
        branch: str = "main",
        token: str | None = None,
        transport: TransportFn | None = None,
        api_base: str = "https://api.github.com",
    ) -> None:
        self.repo = _validate_repo_name(repo)
        self.branch = branch.strip() or "main"
        self.api_base = api_base.rstrip("/")
        self._transport = transport or _default_transport
        self._custom_transport = transport is not None
        self._token = token

    def _get_token(self) -> str | None:
        if self._token is not None and self._token.strip():
            return self._token.strip()
        if self._custom_transport:
            return None
        self._token = resolve_github_token(None)
        return self._token

    def _headers(self, has_body: bool = False) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "gemini-fullstack-hub-client/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        token = self._get_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        return headers

    def _request_json(
        self,
        method: str,
        endpoint: str,
        *,
        payload: dict[str, Any] | None = None,
        allow_statuses: tuple[int, ...] = (200, 201),
    ) -> tuple[int, dict[str, Any] | None]:
        url = f"{self.api_base}{endpoint}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        status, _, raw = self._transport(method, url, self._headers(has_body=body is not None), body)

        parsed: dict[str, Any] | None = None
        if raw:
            try:
                decoded = json.loads(raw.decode("utf-8"))
                if isinstance(decoded, dict):
                    parsed = decoded
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = None

        if status not in allow_statuses:
            detail = (parsed or {}).get("message") if isinstance(parsed, dict) else raw.decode("utf-8", errors="replace")[:200]
            raise GitHubHubError(
                f"GitHub API {method} {endpoint} returned HTTP {status}: {detail}"
            )
        return status, parsed

    def _contents_endpoint(self, rel_path: str, *, include_ref: bool = False) -> str:
        clean = _validate_rel_path(rel_path)
        quoted = urllib.parse.quote(clean, safe="/")
        endpoint = f"/repos/{self.repo}/contents/{quoted}"
        if include_ref:
            endpoint += f"?ref={urllib.parse.quote(self.branch, safe='')}"
        return endpoint

    def _get_content_entry(self, rel_path: str) -> tuple[str, str] | None:
        endpoint = self._contents_endpoint(rel_path, include_ref=True)
        status, data = self._request_json("GET", endpoint, allow_statuses=(200, 404))
        if status == 404 or not data:
            return None
        encoded = data.get("content")
        sha = data.get("sha", "")
        if not isinstance(encoded, str):
            return None
        encoding = str(data.get("encoding", "base64")).lower()
        if encoding == "base64":
            text = base64.b64decode(encoded.encode("ascii")).decode("utf-8")
        else:
            text = encoded
        return text, str(sha)

    def _put_file_with_sha(
        self,
        rel_path: str,
        content: str,
        message: str,
        sha: str | None,
    ) -> tuple[int, dict[str, Any] | None]:
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        payload: dict[str, Any] = {
            "message": message,
            "content": encoded,
            "branch": self.branch,
        }
        if sha:
            payload["sha"] = sha
        endpoint = self._contents_endpoint(rel_path, include_ref=False)
        return self._request_json("PUT", endpoint, payload=payload, allow_statuses=(200, 201, 409))

    def _delete_file(self, rel_path: str, sha: str, message: str) -> dict[str, Any]:
        payload = {
            "message": message,
            "sha": sha,
            "branch": self.branch,
        }
        endpoint = self._contents_endpoint(rel_path, include_ref=False)
        _, data = self._request_json("DELETE", endpoint, payload=payload, allow_statuses=(200,))
        return data or {"deleted": _validate_rel_path(rel_path)}

    def list_files(self) -> list[str]:
        """List all blob file paths on the configured hub branch."""
        branch_quoted = urllib.parse.quote(self.branch, safe="")
        endpoint = f"/repos/{self.repo}/git/trees/{branch_quoted}?recursive=1"
        status, data = self._request_json("GET", endpoint, allow_statuses=(200, 404, 409))
        if status in (404, 409) or not data:
            return []
        tree = data.get("tree")
        if not isinstance(tree, list):
            return []
        paths = [
            str(item["path"])
            for item in tree
            if isinstance(item, dict) and item.get("type") == "blob" and item.get("path")
        ]
        return sorted(paths)

    def read_file(self, rel_path: str) -> str | None:
        """Read UTF-8 text of a file in the hub repository, or None if missing."""
        entry = self._get_content_entry(rel_path)
        return entry[0] if entry is not None else None

    def put_file(self, rel_path: str, content: str, message: str) -> dict[str, Any]:
        """Create or update a file in the hub repository with SHA conflict retry (up to 3 attempts)."""
        clean_path = _validate_rel_path(rel_path)
        for attempt in range(1, _MAX_CONCURRENCY_RETRIES + 1):
            existing = self._get_content_entry(clean_path)
            sha = existing[1] if existing is not None else None
            status, data = self._put_file_with_sha(clean_path, content, message, sha)
            if status in (200, 201):
                return data or {"path": clean_path}
            if status == 409 and attempt < _MAX_CONCURRENCY_RETRIES:
                continue
            raise GitHubHubError(
                f"Conflict updating {clean_path} after {attempt} attempt(s)"
            )
        raise GitHubHubError(f"Failed to update {clean_path}")

    def _update_index_with_retry(
        self,
        *,
        project: str,
        slug: str,
        tag: str,
        git_sha: str | None,
        updated: str,
        latest_run: str | None = None,
    ) -> dict[str, Any]:
        index_path = "projects/INDEX.md"
        for attempt in range(1, _MAX_CONCURRENCY_RETRIES + 1):
            existing = self._get_content_entry(index_path)
            existing_text = existing[0] if existing is not None else None
            existing_sha = existing[1] if existing is not None else None
            rendered = render_projects_index(
                existing_text,
                project=project,
                slug=slug,
                tag=tag,
                git_sha=git_sha,
                updated=updated,
                latest_run=latest_run,
            )
            status, data = self._put_file_with_sha(
                index_path,
                rendered,
                f"Update projects index for {slug}",
                existing_sha,
            )
            if status in (200, 201):
                return data or {"path": index_path}
            if status == 409 and attempt < _MAX_CONCURRENCY_RETRIES:
                continue
            raise GitHubHubError(
                f"Conflict updating {index_path} after {attempt} attempt(s)"
            )
        raise GitHubHubError(f"Failed to update {index_path}")

    def list_inbox_plans(self, project_slug: str | None = None) -> list[dict[str, str]]:
        """List active Markdown plans under projects/<slug>/inbox/ (excluding inbox/old/)."""
        filter_slug = validate_slug(project_slug, field_name="project_slug") if project_slug else None
        results: list[dict[str, str]] = []
        for rel_path in self.list_files():
            parts = PurePosixPath(rel_path).parts
            if len(parts) != 4:
                continue
            if parts[0] != "projects" or parts[2] != "inbox":
                continue
            slug, filename = parts[1], parts[3]
            if not filename.lower().endswith(".md"):
                continue
            if filter_slug and slug != filter_slug:
                continue
            results.append({"project": slug, "filename": filename, "path": rel_path})
        return sorted(results, key=lambda item: item["path"])

    def pull_plans(
        self,
        dest_base: Path,
        *,
        registry: dict[str, Any],
        status_filter: str = "approved",
        project_slug: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Pull approved inbox plans locally, validating secrets/size and archiving before deletion."""
        dest_root = Path(dest_base)
        projects_map = registry.get("projects", {}) if isinstance(registry, dict) else {}
        memory_mode = (
            registry.get("memory_mode")
            if isinstance(registry, dict) and registry.get("memory_mode")
            else load_settings().get("memory_mode", "markdown")
        )
        strict_mode = memory_mode == "obsidian"

        tag_lookup: dict[str, dict[str, Any]] = {}
        for entry in projects_map.values():
            if isinstance(entry, dict) and entry.get("tag"):
                norm_tag = str(entry["tag"]).strip().lstrip("#").lower()
                if norm_tag:
                    tag_lookup[norm_tag] = entry

        all_files = set(self.list_files())
        filter_slug = validate_slug(project_slug, field_name="project_slug") if project_slug else None

        inbox_items: list[dict[str, str]] = []
        for rel_path in sorted(all_files):
            parts = PurePosixPath(rel_path).parts
            if len(parts) != 4 or parts[0] != "projects" or parts[2] != "inbox":
                continue
            slug, filename = parts[1], parts[3]
            if not filename.lower().endswith(".md"):
                continue
            if filter_slug and slug != filter_slug:
                continue
            inbox_items.append({"project": slug, "filename": filename, "path": rel_path})

        report: dict[str, Any] = {
            "pulled": [],
            "skipped": [],
            "rejected": [],
            "unmatched_projects": [],
            "archived": [],
            "dry_run": dry_run,
        }

        normalized_filter = status_filter.strip().lower() if status_filter else ""

        for item in inbox_items:
            slug = item["project"]
            filename = item["filename"]
            rel_path = item["path"]

            fetched = self._get_content_entry(rel_path)
            if fetched is None:
                continue
            content, sha = fetched
            meta, _ = parse_frontmatter(content)

            if normalized_filter and normalized_filter not in {"*", "all"}:
                plan_status = meta.get("status", "").strip().lower()
                if plan_status != normalized_filter:
                    report["skipped"].append(
                        {
                            "path": rel_path,
                            "project": slug,
                            "reason": f"status={plan_status or 'missing'} does not match {status_filter}",
                        }
                    )
                    continue

            try:
                validate_plan_content(content, strict_model_words=strict_mode)
            except LintError as exc:
                report["rejected"].append(
                    {
                        "path": rel_path,
                        "project": slug,
                        "reason": str(exc),
                    }
                )
                continue

            entry = projects_map.get(slug) if isinstance(projects_map, dict) else None
            if entry is None:
                meta_tag = meta.get("tag", "").strip().lstrip("#").lower()
                if meta_tag and meta_tag in tag_lookup:
                    entry = tag_lookup[meta_tag]

            if entry is not None and isinstance(entry, dict):
                target_dir = (
                    Path(entry["handoff_dir"])
                    if entry.get("handoff_dir")
                    else dest_root / slug
                )
            elif not strict_mode:
                target_dir = dest_root / slug
            else:
                report["unmatched_projects"].append(
                    {
                        "path": rel_path,
                        "project": slug,
                        "reason": "Unregistered project and no matching tag in strict obsidian mode",
                    }
                )
                continue

            local_path = _non_colliding_local_path(target_dir, filename)
            archive_path = _non_colliding_remote_archive_path(slug, filename, all_files)

            if dry_run:
                report["pulled"].append(
                    {
                        "project": slug,
                        "source_path": rel_path,
                        "local_path": str(local_path),
                        "archive_path": archive_path,
                    }
                )
                continue

            # Archive remotely BEFORE deleting from inbox to guarantee zero data loss.
            _atomic_write_text(local_path, content)
            self.put_file(
                archive_path,
                content,
                f"Archive consumed inbox plan {filename} for {slug}",
            )
            all_files.add(archive_path)
            self._delete_file(
                rel_path,
                sha,
                f"Remove consumed inbox plan {filename} for {slug}",
            )
            all_files.discard(rel_path)

            pulled_record = {
                "project": slug,
                "source_path": rel_path,
                "local_path": str(local_path),
                "archive_path": archive_path,
            }
            report["pulled"].append(pulled_record)
            report["archived"].append(archive_path)

        return report

    def push_snapshot(
        self,
        project: str,
        slug: str,
        content: str,
        *,
        tag: str = "-",
        git_sha: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Validate and push projects/<slug>/snapshot.md, updating projects/INDEX.md."""
        clean_slug = validate_slug(slug, field_name="slug")
        validate_snapshot_content(content)

        rel_path = f"projects/{clean_slug}/snapshot.md"
        updated = _utc_now_iso()

        if dry_run:
            return {
                "path": rel_path,
                "index_path": "projects/INDEX.md",
                "slug": clean_slug,
                "updated": updated,
                "dry_run": True,
            }

        snap_res = self.put_file(rel_path, content, f"Update snapshot for {clean_slug}")
        idx_res = self._update_index_with_retry(
            project=project,
            slug=clean_slug,
            tag=tag or "-",
            git_sha=git_sha,
            updated=updated,
        )
        return {
            "path": rel_path,
            "index_path": "projects/INDEX.md",
            "slug": clean_slug,
            "updated": updated,
            "dry_run": False,
            "snapshot": snap_res,
            "index": idx_res,
        }

    def push_run_card(
        self,
        card: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Validate and push a Run Card JSON to projects/<slug>/runs/<ts>-<run_id>.json."""
        validated = validate_run_card(card)
        slug = validated["project"]
        filename = run_card_filename(validated)
        rel_path = f"projects/{slug}/runs/{filename}"
        serialized = json.dumps(validated, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

        if dry_run:
            return {
                "path": rel_path,
                "slug": slug,
                "run_id": validated["run_id"],
                "dry_run": True,
            }

        put_res = self.put_file(
            rel_path,
            serialized,
            f"Record run card {validated['run_id']} for {slug}",
        )
        idx_res = self._update_index_with_retry(
            project="",
            slug=slug,
            tag="-",
            git_sha=None,
            updated=validated["created_at"],
            latest_run=validated["run_id"],
        )
        return {
            "path": rel_path,
            "slug": slug,
            "run_id": validated["run_id"],
            "dry_run": False,
            "result": put_res,
            "index": idx_res,
        }

    def push_offload_packet(
        self,
        project_slug: str,
        filename: str,
        content: str,
        *,
        target: str = "ai-studio",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Validate and stage an offload packet under projects/<slug>/offloads/<target>/<filename>."""
        clean_slug = validate_slug(project_slug, field_name="project_slug")
        clean_target = validate_slug(target, field_name="target")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("filename must be a non-empty string")
        if "/" in filename or "\\" in filename or ".." in filename or filename in {".", ".."}:
            raise ValueError(f"Unsafe offload filename: {filename!r}")
        validate_plan_content(content)

        rel_path = f"projects/{clean_slug}/offloads/{clean_target}/{filename.strip()}"
        if dry_run:
            return {
                "path": rel_path,
                "slug": clean_slug,
                "target": clean_target,
                "dry_run": True,
            }

        put_res = self.put_file(
            rel_path,
            content,
            f"Stage {clean_target} offload packet {filename.strip()} for {clean_slug}",
        )
        return {
            "path": rel_path,
            "slug": clean_slug,
            "target": clean_target,
            "dry_run": False,
            "result": put_res,
        }

    def list_runs(self, project_slug: str, limit: int = 10) -> list[dict[str, Any]]:
        """List recent Run Cards for a project, newest first."""
        clean_slug = validate_slug(project_slug, field_name="project_slug")
        if limit <= 0:
            return []

        run_paths: list[str] = []
        for rel_path in self.list_files():
            parts = PurePosixPath(rel_path).parts
            if (
                len(parts) == 4
                and parts[0] == "projects"
                and parts[1] == clean_slug
                and parts[2] == "runs"
                and parts[3].lower().endswith(".json")
            ):
                run_paths.append(rel_path)

        run_paths.sort(reverse=True)
        cards: list[dict[str, Any]] = []
        for rel_path in run_paths[:limit]:
            raw = self.read_file(rel_path)
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    cards.append(parsed)
            except json.JSONDecodeError:
                continue
        return cards

    def read_project_context(
        self,
        project_slug: str,
        include_runs: int = 5,
    ) -> dict[str, Any]:
        """Load snapshot, active inbox plans, and recent Run Cards for a project."""
        clean_slug = validate_slug(project_slug, field_name="project_slug")
        snapshot = self.read_file(f"projects/{clean_slug}/snapshot.md")
        inbox_plans = self.list_inbox_plans(project_slug=clean_slug)
        runs = self.list_runs(clean_slug, limit=include_runs) if include_runs > 0 else []
        return {
            "project": clean_slug,
            "snapshot": snapshot,
            "inbox_plans": inbox_plans,
            "runs": runs,
        }

    def ensure_hub_skeleton(self, dry_run: bool = False) -> dict[str, Any]:
        """Ensure README.md and projects/INDEX.md exist in the hub repository."""
        skeleton_files = {
            "README.md": _HUB_README_TEMPLATE,
            "projects/INDEX.md": _EMPTY_INDEX_TEMPLATE,
        }
        created: list[str] = []
        existing: list[str] = []

        for rel_path, default_content in skeleton_files.items():
            if self.read_file(rel_path) is not None:
                existing.append(rel_path)
                continue
            created.append(rel_path)
            if not dry_run:
                self.put_file(rel_path, default_content, f"Initialize hub skeleton: {rel_path}")

        return {
            "created": created,
            "existing": existing,
            "dry_run": dry_run,
        }
