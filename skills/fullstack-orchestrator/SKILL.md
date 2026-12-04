---
name: fullstack-orchestrator
description: >-
  Master orchestrator for the Gemini Full-Stack plugin ecosystem. Use when running ecosystem health checks (doctor),
  registering repositories with the private GitHub Hub, configuring local Markdown memory or Stop hook mode (advisory vs auto),
  routing tasks across Antigravity, Gemini Web App, AI Studio, Gemini CLI, Gemini Notebook, Google Colab GPU (colab-gpu-bridge v1.2),
  and Google Drive, or inspecting quota status, detours, and handoff hygiene.
---

# Gemini Full-Stack Orchestrator

Coordinate end-to-end engineering across the entire **Google AI Pro & Gemini Full-Stack** ecosystem from Antigravity IDE using pure-stdlib Python tooling, zero-secret Markdown handoffs, and official CLIs/MCP endpoints.

## Plugin CLI & Persistent State

The plugin CLI entrypoint lives at `<plugin>/fullstack.py` (when installed: `~/.gemini/config/plugins/gemini-fullstack/fullstack.py`). Run it with `python`:

```powershell
$PLUGIN = "$HOME\.gemini\config\plugins\gemini-fullstack"
python "$PLUGIN\fullstack.py" doctor
```

All machine-local state is stored under `~/.gemini/fullstack/` (override via `GEMINI_FULLSTACK_HOME`):
- `settings.json` — Hub repo (`<owner>/gemini-fullstack-hub`), handoff mode, Drive folders (`AGY-Handoff`, `ML-Hub`), memory mode (`markdown` default, optional `obsidian`), `stop_hook_mode` (`"advisory"` default | `"auto"`), quota soft caps, and `colab-gpu-bridge` path.
- `projects.json` — Registry mapping `<slug>` → local repo path, tag, handoff dir, `docs/` dir, Hub repo, `notebook_id`, and Drive folder.
- `handoffs/<slug>/` — Plain Markdown synced plans (with `old/` archive).
- `offloads/<slug>/` — Staged AI Studio Web / Notebook context packets.
- `pending_runcards/` — Offline-queued Run Card JSONs captured by hooks or awaiting Hub sync.
- `quota_ledger.json` & `telemetry.jsonl` — Daily UTC usage counters and append-only audit log.

---

## 1. Day-1 Setup & Health Check (`doctor`)

1. **Inspect ecosystem readiness:**
   ```powershell
   python "$PLUGIN\fullstack.py" doctor
   ```
   Verifies:
   - `gh` CLI authentication and private GitHub Hub reachability (`1A-github`)
   - Installed `gdrive` and `gdocs` plugins (`1B` Drive fallback & `ML-Hub` binary warehouse)
   - Available offload pools (`aistudio-web`, `@google/gemini-cli`, optional `GEMINI_API_KEY` / `gemini-api`)
   - Installed `colab-gpu-bridge` v1.2 plugin and Colab GPU status
   - Optional Tier 2 GCP ADC MCP proxies (`gemini-fullstack-notebook`, `gemini-fullstack-colab`)
   - Active `Stop` hook mode (`advisory` vs `auto`)

2. **Bootstrap the private GitHub Hub (once per user):**
   ```powershell
   python "$PLUGIN\scripts\setup_hub_repo.py" --dry-run
   python "$PLUGIN\scripts\setup_hub_repo.py"
   ```
   Automatically resolves your GitHub username via `gh api user --jq .login` (zero hardcoded usernames), creates a **private** `gemini-fullstack-hub` repo if missing, initializes `README.md` and `projects/INDEX.md`, and saves `hub_repo` in `~/.gemini/fullstack/settings.json`.

3. **Register the current workspace repository:**
   ```powershell
   python "$PLUGIN\fullstack.py" register --project "My App" --repo "."
   ```
   Optional flags: `--tag <tag>`, `--notebook-id <id>`, `--handoff-mode 1A-github|1B`.

---

## 2. Routing Tasks Across the Ecosystem

Pick the highest-leverage surface for each subtask and load its dedicated skill:

| Need | Surface | Action / Companion Skill |
| :--- | :--- | :--- |
| Pull Gemini Web plans, push `snapshot.md`, log Run Cards, sync via Drive fallback | **GitHub Hub (`1A-github`) / Drive (`1B`)** | Load **`hub-sync`** |
| 1M+ token codebase/log debugging, AI Studio Build prototyping, multimodal video/audio/PDF review (Google AI Pro, zero API key) | **AI Studio Web App** | Load **`ai-studio-offload`** (Path A: `aistudio-web`) |
| Headless bulk summaries, log triage, boilerplate, second-opinion review (~1,000–1,500 req/day separate Google Account quota) | **`@google/gemini-cli`** | Load **`ai-studio-offload`** (Path B: `gemini-cli`) |
| Scripted media/video/TTS/Deep Research (when `GEMINI_API_KEY` is set) | **Gemini API / `gemini-api`** | Load **`ai-studio-offload`** (Path C: `aistudio-api`) |
| Source-grounded synthesis over specs, papers, PDFs, or multi-doc corpora | **Gemini Notebook / NotebookLM** | Load **`notebook-research`** |
| ML training, PyTorch, LoRA fine-tuning, heavy simulations, Blender 3D Cycles GPU renders | **Google Colab GPU (`colab-gpu-bridge` v1.2)** | Automatically load **`colab-gpu-bridge`**, save binaries to Drive `ML-Hub/`, then run `fullstack.py log-run` |

### Automatic Colab GPU Handoff Rule
Whenever a task requires CUDA VRAM, ML training, PyTorch/LoRA fine-tuning, heavy simulation baking, or Blender 3D Cycles rendering:
1. Immediately load the **`colab-gpu-bridge`** skill (v1.2).
2. Route execution to Colab GPU (keeping lightweight inspection/prototyping local).
3. Persist large outputs (`.pt`, `.safetensors`, `.blend`, `.png`, `.mp4`, datasets) to Google Drive **`ML-Hub/{datasets,checkpoints,renders,media,colab-runs}/<slug>/`** — never commit them to the GitHub Hub.
4. Record a lightweight JSON Run Card with metrics and the Drive URL via `python "$PLUGIN\fullstack.py" log-run ...` so both Antigravity and Gemini Web App see the results.

---

## 3. Configuration, Stop Hook Mode & Daily Operations

### Toggle Stop Hook Mode (`advisory` ↔ `auto`)
The `Stop` hook defaults to **`"advisory"`** (fast `< 150ms` local check that gently reminds you if a snapshot or pending Run Card needs syncing). Switch modes anytime:

```powershell
# Enable automatic snapshot / pending Run Card sync on Stop
python "$PLUGIN\fullstack.py" config --stop-mode auto

# Return to lightweight non-blocking advisory reminders (default)
python "$PLUGIN\fullstack.py" config --stop-mode advisory
```

### Status, Quota Ledger, Detours & Hygiene
- **Inspect projects & daily quota ledger:**
  ```powershell
  python "$PLUGIN\fullstack.py" status
  ```
- **Package a Gemini Notebook research detour packet (and optionally push a Hub snapshot):**
  ```powershell
  python "$PLUGIN\fullstack.py" detour --project <slug> --title "Investigate caching" --question "Compare strategies..." --input src\cache.py --push-snapshot
  ```
- **Archive stale handoffs (>14 days) safely into `old/`:**
  ```powershell
  python "$PLUGIN\fullstack.py" hygiene --dry-run
  python "$PLUGIN\fullstack.py" hygiene
  ```
- **Optional Tier 2 (GCP Managed Notebook & Colab MCP):**
  ```powershell
  python "$PLUGIN\fullstack.py" enable-mcp --gcp-project <YOUR_GCP_PROJECT_ID>
  ```

---

## 4. Verification & Guardrails

- Confirm `fullstack.py doctor` reports zero fatal errors before syncing.
- Never include API keys, OAuth tokens, `.env` values, or personal PII in Hub snapshots, plans, Run Cards, or Drive handoff docs (`core/linter.py` enforces this automatically).
- Never scrape consumer web UIs (`gemini.google.com`, `aistudio.google.com`, NotebookLM) or extract internal Antigravity OAuth credentials.
