---
name: notebook-research
description: >-
  Conduct source-grounded technical research with Gemini Notebook / NotebookLM. Use when synthesizing research papers,
  specifications, PDFs, or multi-file codebase digests, staging clean Markdown source packets into Google Drive
  (AGY-Handoff/notebook-sources/), linking a notebook_id to a project snapshot, or using the optional official GCP
  Notebook MCP proxy (notebook.googleapis.com/mcp).
---

# Gemini Notebook & Source-Grounded Research

Ground architectural decisions, literature reviews, and API designs in curated sources using **Gemini Notebook / NotebookLM** — with zero-cost Google Drive staging out of the box (Tier 1) and optional official GCP Notebook MCP integration (Tier 2).

## Choose Your Integration Tier

| Tier | Mode | Prerequisites | Capabilities |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Default — Zero GCP)** | **Drive Source Staging (`AGY-Handoff/notebook-sources/`)** | Installed `gdrive` / `gdocs` plugins + Google AI Pro | Bundle secret-free repo digests & specs into Drive for one-click Notebook import; link `notebook_id` in `snapshot.md` for Gemini Web App planner grounding |
| **Tier 2 (Optional — GCP ADC)** | **Official Notebook MCP (`gemini-fullstack-notebook`)** | GCP project with Notebook MCP enabled + `gcloud auth application-default login` | Direct live MCP queries against `https://notebook.googleapis.com/mcp` from Antigravity via `mcp_proxies/adc_mcp_proxy.py` |

---

## 1. Tier 1 Workflow — Stage Sources via Google Drive (Zero GCP Required)

### Step 1 — Bundle Clean Markdown Source Packets (`detour`)
Prepare focused, secret-scanned source packets from your codebase, ADRs, or benchmark notes using `fullstack.py detour` (backed by `core/drive_bridge.py:prepare_notebook_source_packet`):
```powershell
$PLUGIN = "$HOME\.gemini\config\plugins\gemini-fullstack"
python "$PLUGIN\fullstack.py" detour `
  --project <slug> `
  --title "Architecture Digest" `
  --question "Synthesize key architecture contracts and open tradeoffs from these sources" `
  --input README.md `
  --input docs\CONTRACTS.md `
  --push-snapshot
```
- Uses `core/drive_bridge.py` (`prepare_notebook_source_packet`) and `core/linter.py` (`scan_secrets`) so zero secrets or PII enter your notebook corpus.
- Writes clean, self-contained Markdown into `~/.gemini/fullstack/offloads/<slug>/` and optionally pushes a matching research snapshot to the Hub (`--push-snapshot`).

### Step 2 — Upload to Google Drive `AGY-Handoff/notebook-sources/<slug>/`
1. Use the **`gdrive`** skill (`gdrive` CLI) to upload the staged Markdown packet (and any reference PDFs/specs) into **`MyDrive/AGY-Handoff/notebook-sources/<slug>/`** (or convert to a Google Doc via **`gdocs`**).
2. In **NotebookLM / Gemini Notebook**, click **Add source → Google Drive** and select the files from `AGY-Handoff/notebook-sources/<slug>/`.

### Step 3 — Link the Notebook ID to Your Project
Record the Notebook ID in the project registry so both Antigravity and the Gemini Web App **`fullstack-planner`** skill reference the same grounded corpus:
```powershell
python "$PLUGIN\fullstack.py" register --project "<Project Name>" --repo "." --notebook-id "<NOTEBOOK_ID>"
```
Then refresh `projects/<slug>/snapshot.md` with `fullstack.py push-snapshot`.

---

## 2. Tier 2 Workflow — Official Google Notebook MCP (Optional)

When you have a Google Cloud project with the managed Notebook MCP service enabled:

1. **Authenticate GCP Application Default Credentials** (never reuse Antigravity's internal OAuth tokens):
   ```powershell
   gcloud auth application-default login
   ```
2. **Generate `mcp_config.json` with an isolated proxy venv:**
   ```powershell
   python "$PLUGIN\fullstack.py" enable-mcp --gcp-project <YOUR_GCP_PROJECT_ID>
   ```
   This materializes `~/.gemini/config/plugins/gemini-fullstack/mcp_config.json` from `mcp_config.template.json` using the namespaced server ID **`gemini-fullstack-notebook`** (`https://notebook.googleapis.com/mcp`) and **`gemini-fullstack-colab`** (`https://colaboratory.googleapis.com/mcp`) via `mcp_proxies/adc_mcp_proxy.py`.
3. **Query grounded sources directly in Antigravity:**
   - Once enabled, invoke the `gemini-fullstack-notebook` MCP tools to search notebook sources, synthesize answers with citations, and verify assumptions before editing code.

---

## 3. Closing the Research-to-Code Loop

1. **Separate grounded facts from hypotheses:** When summarizing Notebook outputs into an ADR, plan, or `snapshot.md`, cite the source document names explicitly.
2. **Feed research into planning or execution:**
   - For multi-phase architecture plans, attach the Notebook in **Gemini Web App** (`gemini.google.com`) with the **`fullstack-planner`** skill to write an approved plan into the Hub (`projects/<slug>/inbox/`).
   - For immediate local implementation, save the synthesis into `~/.gemini/fullstack/handoffs/<slug>/` (and optionally repo `docs/`).
3. **Keep heavy raw PDFs & datasets out of GitHub Hub:** Store large source PDFs, papers, audio briefings, and datasets in Google Drive (`AGY-Handoff/notebook-sources/` or `ML-Hub/datasets/`) and keep only compact Markdown digests in the Hub.

## Guardrails

- **Never scrape NotebookLM consumer web pages** or extract browser cookies/tokens.
- **Never upload secrets, credentials, or `.env` files** into Notebook sources or Drive staging folders.
- **Never commit `mcp_config.json` with project-specific local paths** to public repositories; keep `mcp_config.template.json` clean and let `enable-mcp` generate the local config.
