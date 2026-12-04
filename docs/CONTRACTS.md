# Shared Interface Contracts (`gemini-fullstack`)

All modules MUST target **Python >= 3.10** (tested on **Windows Python 3.14.7**) using **pure Python standard library only** (except `mcp_proxies/adc_mcp_proxy.py`, which uses `google-auth` + `httpx` inside an optional isolated venv).

## Persistent State Paths (`~/.gemini/fullstack/`, override via `GEMINI_FULLSTACK_HOME`)
- `settings.json`: user configuration (`version`, `hub_repo`, `hub_branch`, `handoff_mode`, `drive_handoff_folder`, `drive_ml_hub_folder`, `memory_mode`, `handoffs_dir`, `obsidian_vault`, `stop_hook_mode` (`"advisory"` | `"auto"`), `default_offload_provider`, `daily_quota_soft_caps`, `colab_bridge_path`)
- `projects.json`: project registry (`{"version": 1, "projects": { "<slug>": { "project", "slug", "tag", "repo", "handoff_dir", "docs_dir", "handoff_mode", "hub_repo", "notebook_id", "drive_folder", "updated_at" } }}`)
- `quota_ledger.json`: daily UTC counters (`{"date": "YYYY-MM-DD", "counts": {...}, "last_events": [...]}`)
- `telemetry.jsonl`: append-only JSONL telemetry events
- `handoffs/<slug>/`: local synced plans + `old/` archive
- `offloads/<slug>/`: staged AI Studio Web / Notebook offload packets
- `pending_runcards/`: Run Card JSONs captured by hooks or awaiting hub upload

## Module Contracts

### `core/config.py`
- `DEFAULT_SETTINGS: dict[str, Any]`
- `get_fullstack_home() -> Path`
- `load_settings(path: Path | None = None) -> dict[str, Any]`
- `save_settings(settings: dict[str, Any], path: Path | None = None) -> Path`
- `update_settings(path: Path | None = None, **kwargs: Any) -> dict[str, Any]`
- `slugify(value: str, field_name: str = "value") -> str`
- `load_registry(path: Path | None = None) -> dict[str, Any]`
- `save_registry(data: dict[str, Any], path: Path | None = None) -> Path`
- `register_project(project: str, repo: str | Path, *, tag: str | None = None, handoff_mode: str | None = None, hub_repo: str | None = None, notebook_id: str | None = None, obsidian_vault: str | None = None, register_only: bool = False, registry_path: Path | None = None) -> dict[str, Any]`
- `find_project_for_path(cwd: str | Path, registry_path: Path | None = None) -> dict[str, Any] | None`
- `record_quota_event(provider: str, action: str, meta: dict[str, Any] | None = None, *, home: Path | None = None) -> dict[str, Any]`
- `get_quota_summary(home: Path | None = None) -> dict[str, Any]`
- `append_telemetry(event: dict[str, Any], *, home: Path | None = None) -> Path`

### `core/linter.py`
- `class LintError(ValueError)`
- `MAX_PLAN_BYTES = 204_800`
- `MAX_SNAPSHOT_BYTES = 16_384`
- `MAX_RUN_CARD_BYTES = 16_384`
- `scan_secrets(text: str) -> list[str]`
- `validate_slug(slug: str, field_name: str = "slug") -> str`
- `validate_tag(tag: str | None) -> str | None`
- `validate_plan_content(content: str, *, strict_model_words: bool = False) -> None`
- `validate_snapshot_content(content: str) -> None`
- `parse_frontmatter(content: str) -> tuple[dict[str, str], str]`
- `ensure_frontmatter(content: str, fields: dict[str, str]) -> str`
- `format_timestamp_suffix(dt: datetime | None = None) -> str` (`-YYYYMMDD-HHMM`)
- `safe_archive_path(target_dir: Path, filename: str) -> Path`

### `core/run_cards.py`
- `class RunCardError(ValueError)`
- `VALID_KINDS = frozenset({"ml", "blender", "python", "offload"})`
- `validate_run_card(payload: dict[str, Any]) -> dict[str, Any]`
- `build_run_card(project: str, run_id: str, metrics: dict[str, int | float], *, kind: str = "python", gpu: str | None = None, elapsed_sec: float | None = None, artifacts: list[str] | None = None, drive_url: str | None = None, drive_path: str | None = None, notes: str = "") -> dict[str, Any]`
- `run_card_filename(card: dict[str, Any]) -> str`
- `write_run_card_local(card: dict[str, Any], dest_dir: Path) -> Path`

### `core/github_hub.py`
- `resolve_github_token(explicit: str | None = None) -> str`
- `render_projects_index(existing: str | None, *, project: str, slug: str, tag: str, git_sha: str | None, updated: str, latest_run: str | None = None) -> str`
- `class GitHubHubClient`:
  - `__init__(self, repo: str, *, branch: str = "main", token: str | None = None, transport=None, api_base="https://api.github.com")`
  - `list_files() -> list[str]`
  - `read_file(rel_path: str) -> str | None`
  - `put_file(rel_path: str, content: str, message: str) -> dict[str, Any]`
  - `list_inbox_plans(project_slug: str | None = None) -> list[dict[str, str]]`
  - `pull_plans(dest_base: Path, *, registry: dict[str, Any], status_filter: str = "approved", project_slug: str | None = None, dry_run: bool = False) -> dict[str, Any]`
  - `push_snapshot(project: str, slug: str, content: str, *, tag: str = "-", git_sha: str | None = None, dry_run: bool = False) -> dict[str, Any]`
  - `push_run_card(card: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]`
  - `push_offload_packet(project_slug: str, filename: str, content: str, *, target: str = "ai-studio", dry_run: bool = False) -> dict[str, Any]`
  - `list_runs(project_slug: str, limit: int = 10) -> list[dict[str, Any]]`
  - `read_project_context(project_slug: str, include_runs: int = 5) -> dict[str, Any]`
  - `ensure_hub_skeleton(dry_run: bool = False) -> dict[str, Any]`

### `core/drive_bridge.py`
- `prepare_aistudio_web_packet(project: str, title: str, prompt: str, *, context_files: list[Path] | None = None, out_dir: Path | None = None, task_type: str = "general") -> dict[str, Any]`
- `prepare_notebook_source_packet(project: str, title: str, body: str, *, context_files: list[Path] | None = None, out_dir: Path | None = None) -> dict[str, Any]`
- `normalize_drive_doc_plan(raw_markdown: str, *, project: str, title: str, status: str = "approved") -> str`
- `format_sheets_runcard_row(card: dict[str, Any]) -> list[str]`

### `core/hygiene.py`
- `run_hygiene(handoffs_root: Path, *, max_age_days: int = 14, dry_run: bool = False) -> dict[str, Any]`

### `core/offloader.py`
- `detect_available_pools(settings: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]`
- `offload_task(prompt: str, *, provider: str = "auto", task_type: str = "general", input_files: list[Path] | None = None, model: str | None = None, json_schema: dict[str, Any] | None = None, project: str | None = None, out_path: Path | None = None, dry_run: bool = False) -> dict[str, Any]`

### `fullstack.py` (Root Entrypoint -> `core/cli.py`)
Subcommands: `doctor`, `config`, `init`, `register`, `status`, `pull`, `push-snapshot`, `log-run`, `offload`, `detour`, `hygiene`, `enable-mcp`.

## Hygiene Invariants
- Never hardcode PII, secrets, API keys, or personal usernames in library source code or tests (read defaults from settings/env).
- Construct synthetic secret test strings via concatenation (`"AIza" + "Sy..."`, `"ghp_" + "..."`, `"sk-" + "..."`) so GitHub Secret Scanning never flags unit tests.
- All hooks MUST fail open (catch unexpected exceptions and emit `{}` so they never crash Antigravity) and run in `< 150ms` locally.
