# Gemini Full-Stack Orchestrator (`gemini-fullstack`)

> **Interactive Showcase & Operator Guide:** Visit the live **[GitHub Pages Showcase](https://the-kringel.github.io/gemini-fullstack/)** or open [`docs/index.html`](docs/index.html) locally (deployed automatically via [`.github/workflows/pages.yml`](.github/workflows/pages.yml)).

An Antigravity IDE plugin that unifies your entire **Google AI Pro & Gemini Full-Stack** workflow — **Antigravity IDE**, **Gemini Web App**, **Google AI Studio**, **`@google/gemini-cli`**, **Gemini Notebook**, **Google Colab GPU (`colab-gpu-bridge` v1.2)**, **Private GitHub Hub**, and **Google Drive / Docs** — with zero-secret Markdown handoffs, quota-pool offloading, and pure-stdlib Python tooling.

---

## Ecosystem Architecture

![Gemini Full-Stack Closed-Loop Ecosystem Topology](assets/ecosystem-loop.svg)

<details>
<summary>View Mermaid source diagram &amp; Lifecycle Hooks visual</summary>

![Antigravity Lifecycle Hooks and Colab v1.2 Run Card](assets/hooks-runcard.svg)

```mermaid
flowchart LR
    AGY["Antigravity IDE (Local Execution + Hooks)"]
    MEM["Local Markdown Store (~/.gemini/fullstack/handoffs)"]
    HUB["Private GitHub Hub (1A-github: INDEX, snapshot, runs, inbox)"]
    WEB["Gemini Web App (fullstack-planner skill)"]
    DRV["Google Drive + Docs (1B Fallback AGY-Handoff + ML-Hub Binaries)"]
    AIS["AI Studio Web (Google AI Pro, 1M+ Tokens, Build)"]
    CLI["@google/gemini-cli (Separate Daily Quota) & Optional API"]
    NB["Gemini Notebook / NotebookLM (Tier 1 Drive / Tier 2 MCP)"]
    GPU["Google Colab GPU (colab-gpu-bridge v1.2: ML, PyTorch, Blender)"]

    AGY <--> MEM
    AGY <-->|"pull / push-snapshot / log-run"| HUB
    WEB <-->|"GitHub MCP (1A-github)"| HUB
    AGY <-->|"gdrive / gdocs"| DRV
    WEB <-.->|"Drive Fallback (1B)"| DRV
    AGY -->|"Path A: Staged Packets"| DRV
    DRV <--> AIS
    DRV <--> NB
    AGY <-->|"Path B/C: Headless Offload"| CLI
    AGY <-->|"Auto GPU Route"| GPU
    GPU -->|"Heavy Binaries (ML-Hub)"| DRV
    GPU -->|"JSON Run Cards"| HUB
```

</details>

### Core Design Pillars
- **Plain Markdown Local Memory:** All synced plans live as plain Markdown under `~/.gemini/fullstack/handoffs/<slug>/` (plus optional per-repo `docs/` mirroring and optional Obsidian mode).
- **Private GitHub Hub (`1A-github`):** Lightweight text/JSON state (`projects/INDEX.md`, `projects/<slug>/snapshot.md`, `projects/<slug>/runs/*.json`, `projects/<slug>/inbox/`) discovered dynamically via authenticated `gh` CLI — zero hardcoded usernames.
- **Google Drive & Docs (`gdrive` + `gdocs`):** Heavy binary warehouse (`ML-Hub/{datasets,checkpoints,renders,media,colab-runs}/`), `$0` fallback handoff bridge (`AGY-Handoff/`), and AI Studio / Notebook staging shelf.
- **Modular `colab-gpu-bridge` v1.2 Integration:** Automatically triggers `colab-gpu-bridge` for ML training, PyTorch/LoRA, simulations, and Blender 3D Cycles rendering, logging compact JSON Run Cards back to the Hub.
- **Fast, Fail-Open Hooks (`< 150ms`):** Session context injection, quota/GPU routing, pre-tool secret/binary guards, post-tool Run Card capture, and a toggleable `Stop` checkpoint hook (`"advisory"` default ↔ `"auto"`).

---

## 3-Tier Quick Start

### Tier 0 — Day 1 Setup (`$0`, Zero GCP, Zero API Key)

1. **Install the plugin into Antigravity:**
   ```powershell
   python scripts\install_plugin.py --dry-run
   python scripts\install_plugin.py
   ```
   Installs cleanly to `~/.gemini/config/plugins/gemini-fullstack/` (preserving any existing `mcp_config.json`).

2. **Bootstrap your private GitHub Hub (`1A-github`):**
   ```powershell
   gh auth status
   python scripts\setup_hub_repo.py --dry-run
   python scripts\setup_hub_repo.py
   ```
   Detects your GitHub username dynamically via `gh api user --jq .login`, creates a private `<user>/gemini-fullstack-hub` repository, seeds `README.md` and `projects/INDEX.md`, and saves `hub_repo` in `~/.gemini/fullstack/settings.json`.

3. **Upload the Planner Skill to Gemini Web App (one-time):**
   - Open [`gemini.google.com`](https://gemini.google.com/) → **Customize → Skills**.
   - Upload `web-skills/fullstack-planner/SKILL.md`.
   - Enable the GitHub MCP connector (`1A-github`) or Google Workspace/Drive extension (`1B` fallback).

4. **Verify health & register your first repository:**
   ```powershell
   $PLUGIN = "$HOME\.gemini\config\plugins\gemini-fullstack"
   python "$PLUGIN\fullstack.py" doctor
   python "$PLUGIN\fullstack.py" register --project "My Project" --repo "."
   ```

---

### Tier 1 — Quota-Pool Offloading (AI Studio Web Pro + Gemini CLI + Optional API)

Keep Antigravity quota focused on multi-file editing and tests by offloading across three compliant paths:

- **Path A — AI Studio Web App + Google AI Pro (`--provider aistudio-web`, Zero API Key):**
  Stage secret-scanned 1M+ token context, **AI Studio Build**, or multimodal video/audio/PDF packets into `~/.gemini/fullstack/offloads/<slug>/`, Drive `AGY-Handoff/ai-studio/`, or Hub `projects/<slug>/offloads/ai-studio/`:
  ```powershell
  python "$PLUGIN\fullstack.py" offload --provider aistudio-web --project <slug> --prompt "..." --input src\app.py --push-to-hub
  ```
- **Path B — `@google/gemini-cli` (`--provider gemini-cli`, Separate ~1,000–1,500 req/day Quota):**
  Install once (`npm install -g @google/gemini-cli` then `gemini` to sign in with your Google account) and offload headless summaries, log triage, boilerplate, or second-opinion reviews:
  ```powershell
  python "$PLUGIN\fullstack.py" offload --provider gemini-cli --project <slug> --prompt "..." --input test.log
  ```
- **Path C — Optional Gemini API (`--provider aistudio-api` / `gemini-api` CLI):**
  Activated automatically when `GEMINI_API_KEY` is set in your environment for scripted batch pipelines, media/video/TTS generation, and Deep Research.

---

### Tier 2 — Optional GCP Managed Notebook & Colab MCP

Only needed if you want direct live MCP tool access to Google's managed Notebook and Colab MCP endpoints (`https://notebook.googleapis.com/mcp` and `https://colaboratory.googleapis.com/mcp`):

```powershell
gcloud auth application-default login
python "$PLUGIN\fullstack.py" enable-mcp --gcp-project <YOUR_GCP_PROJECT_ID>
```

This creates an isolated Python virtual environment at `~/.gemini/fullstack/mcp_venv` (installing `google-auth` + `httpx` without touching your global Python) and materializes `mcp_config.json` from `mcp_config.template.json` with namespaced servers **`gemini-fullstack-notebook`** and **`gemini-fullstack-colab`**.

---

## Stop Hook Mode: `"advisory"` ↔ `"auto"`

The `Stop` lifecycle hook defaults to **`"advisory"`** mode (fast, non-blocking reminder when snapshots or pending Run Cards are ready to sync). Toggle effortlessly at any time:

```powershell
# Switch to automatic snapshot / pending Run Card sync on Stop
python "$HOME\.gemini\config\plugins\gemini-fullstack\fullstack.py" config --stop-mode auto

# Switch back to advisory mode (default)
python "$HOME\.gemini\config\plugins\gemini-fullstack\fullstack.py" config --stop-mode advisory
```

---

## CLI Quick Reference (`fullstack.py`)

| Command | Purpose |
| :--- | :--- |
| `doctor` | Inspect `gh` Hub, `gdrive`/`gdocs`, offload pools, `colab-gpu-bridge`, hooks, and optional Tier 2 MCP |
| `config` | Inspect or update `~/.gemini/fullstack/settings.json` (including `--stop-mode advisory\|auto`) |
| `init` / `register` | Register a local repo (`--project`, `--repo`, `--tag`, `--notebook-id`, `--handoff-mode`) |
| `status` | Show registered projects, pending Run Cards, and daily UTC quota ledger counters |
| `pull` | Pull `status: approved` timestamped plans from private GitHub Hub into local Markdown handoffs |
| `push-snapshot` | Secret-lint and push `projects/<slug>/snapshot.md` + update `projects/INDEX.md` |
| `log-run` | Validate and push a compact JSON Run Card (`ml` / `blender` / `python` / `offload`) with Drive links |
| `offload` | Route tasks via `auto`, `aistudio-web`, `gemini-cli`, or `aistudio-api` with pre-flight secret scanning |
| `detour` | Package a secret-scanned Gemini Notebook research detour packet (and optionally push a Hub snapshot) |
| `hygiene` | Archive stale handoff plans (>14 days) into `old/` safely (`--dry-run` supported) |
| `enable-mcp` | Provision isolated `~/.gemini/fullstack/mcp_venv` and generate `mcp_config.json` from template |

---

## ToS & Security Guardrails

1. **No Consumer UI Scraping:** Never automates, scrapes, or calls undocumented endpoints on `gemini.google.com`, `aistudio.google.com`, or NotebookLM. Uses official CLIs (`gh`, `gdrive`, `gdocs`, `gemini`, `gemini-api`), official managed MCP endpoints, and staged file handoffs.
2. **Strict Credential Isolation:** Never reads, copies, or reuses internal Antigravity OAuth tokens or browser session cookies. Optional Tier 2 MCP proxies use strictly `google.auth.default()` (GCP ADC).
3. **Zero Secrets in Handoffs:** `core/linter.py` scans every plan, snapshot, Run Card, and offload packet for API keys, PATs, private keys, and credentials before upload.
4. **Zero Binaries in GitHub Hub:** Datasets, model checkpoints, `.blend` files, renders, and videos belong in Google Drive `ML-Hub/` and are linked by URL/path inside lightweight JSON Run Cards.
5. **Fail-Open Hooks:** All hooks execute locally in `< 150ms` and emit `{}` on unexpected errors so they never block or crash Antigravity.
