---
name: hub-sync
description: >-
  Synchronize plans, project snapshots, and ML/Colab/Blender Run Cards between Antigravity IDE, the private GitHub Hub (1A-github),
  local plain Markdown handoffs, and Google Drive/Docs (AGY-Handoff 1B fallback and ML-Hub binary warehouse).
  Use when pulling approved Gemini Web App plans, pushing snapshot.md updates, logging Colab/experiment Run Cards, or running handoff hygiene.
---

# Hub Sync (`1A-github` + Google Drive `1B` & `ML-Hub`)

Keep **Antigravity IDE** and **Gemini Web App** (`gemini.google.com`) continuously aligned using lightweight, secret-free Markdown and JSON files — while routing heavy binary artifacts to **Google Drive**.

## Storage Responsibilities

| Store | Path / Structure | Contents | Size Policy |
| :--- | :--- | :--- | :--- |
| **Local Memory (Plain Markdown)** | `~/.gemini/fullstack/handoffs/<slug>/` (+ optional per-repo `docs/` or Obsidian mode) | Pulled plans (`*-YYYYMMDD-HHMM.md`), `old/` archive | Text only (`<= 200 KB` per plan) |
| **Private GitHub Hub (`1A-github`)** | `<owner>/gemini-fullstack-hub` (`projects/INDEX.md`, `projects/<slug>/snapshot.md`, `projects/<slug>/runs/*.json`, `projects/<slug>/inbox/`, `projects/<slug>/offloads/`) | Project index, snapshots, Run Cards, approved Web plans, text offload packets | Lightweight text/JSON only (`<= 16 KB` snapshots & Run Cards; ZERO binaries) |
| **Google Drive Handoff (`1B` Fallback)** | `MyDrive/AGY-Handoff/` (`<slug>/`, `ai-studio/`, `notebook-sources/`) | `$0` fallback Docs when Gemini Web GitHub MCP is unavailable or on mobile; AI Studio & Notebook source staging | Markdown / Google Docs |
| **Google Drive Binary Warehouse** | `MyDrive/ML-Hub/{datasets,checkpoints,renders,media,colab-runs}/` | Datasets, PyTorch/LoRA weights, `.blend` files, Cycles PNG/MP4 renders, media outputs | Unlimited binary storage; link via Drive URL inside JSON Run Cards |

---

## 1. Pulling Approved Plans (`pull`)

### Primary Path (`1A-github` Private GitHub Hub)
```powershell
$PLUGIN = "$HOME\.gemini\config\plugins\gemini-fullstack"
python "$PLUGIN\fullstack.py" pull --dry-run
python "$PLUGIN\fullstack.py" pull
```
- Optional filter: `--project <slug>`
- Pulls only `status: approved` Markdown plans from `projects/<slug>/inbox/` by default.
- Validates frontmatter, size (`<= 200 KB`), and runs `core/linter.py` secret scanning before writing to `~/.gemini/fullstack/handoffs/<slug>/`.
- Preserves timestamped filenames (`-YYYYMMDD-HHMM.md`) and never overwrites an existing local plan.

### Fallback Path (`1B` Google Drive / Google Docs)
When the user planned on mobile or without Gemini Web GitHub MCP:
1. Use the **`gdrive`** skill (`gdrive` CLI) to locate the new plan Doc under `AGY-Handoff/` (or `AGY-Handoff/<slug>/`).
2. Use the **`gdocs`** skill (`gdocs` CLI) or `gdrive` export to fetch the Doc as Markdown.
3. Normalize frontmatter and secret-lint using `core/drive_bridge.py` (`normalize_drive_doc_plan`) and save into `~/.gemini/fullstack/handoffs/<slug>/<topic>-YYYYMMDD-HHMM.md`.

---

## 2. Pushing a Project Snapshot (`push-snapshot`)

After completing a milestone, refactor, or investigation, update `projects/<slug>/snapshot.md` so Gemini Web App (`fullstack-planner`) starts every planning turn with ground truth:

1. **Draft a crisp snapshot (`<= 16 KB`, zero secrets/PII)** containing:
   - Project goal, active branch, and latest Git SHA
   - Current architecture & key files
   - Recently completed milestones & passing test summary
   - Open blockers, tradeoffs, or questions for the planner
   - Linked `notebook_id` (if using Gemini Notebook) and notable recent Run Cards
2. **Push to the GitHub Hub (`1A-github`):**
   ```powershell
   python "$PLUGIN\fullstack.py" push-snapshot --project <slug> --file path\to\snapshot.md
   ```
   Automatically scans for secrets, enforces the 16 KB cap, pushes `projects/<slug>/snapshot.md`, and updates the project's row in `projects/INDEX.md`.
3. **Optional `1B` Drive Mirror (for mobile / no-MCP Web App access):**
   If the user works in Gemini Web App without GitHub MCP, mirror the same concise `snapshot.md` to a Google Doc inside `AGY-Handoff/<slug>/` using the `gdocs` / `gdrive` plugins.

---

## 3. Logging ML, Colab GPU, Blender & Offload Run Cards (`log-run`)

Every significant GPU or compute run (especially via **`colab-gpu-bridge` v1.2**) should emit a compact Run Card (`<= 16 KB` JSON) into `projects/<slug>/runs/`:

1. **Store heavy artifacts in Google Drive `ML-Hub/`:**
   - Upload checkpoints, renders, `.blend`, videos, or datasets to `ML-Hub/{datasets,checkpoints,renders,media,colab-runs}/<slug>/` via Colab Drive mount or `gdrive`.
   - Copy the Drive path and/or Drive URL (do NOT copy binaries into the Hub repo).
2. **Log the structured Run Card:**
   ```powershell
   python "$PLUGIN\fullstack.py" log-run `
     --project <slug> `
     --run-id "lora-v3-20261204" `
     --kind ml `
     --gpu "L4-24GB" `
     --elapsed-sec 412.5 `
     --metric "val_loss=0.318" `
     --metric "eval_acc=0.942" `
     --drive-path "ML-Hub/checkpoints/<slug>/lora-v3" `
     --notes "Cosine LR 2e-4, rank 16, converged cleanly"
   ```
   Valid `--kind` values: `ml`, `blender`, `python`, `offload`.
3. **Offline resilience:** If the Hub is unreachable, the Run Card is written cleanly to `~/.gemini/fullstack/pending_runcards/` and synced on the next push.

---

## 4. Handoff Hygiene (`hygiene`)

Keep local handoff directories clutter-free without deleting history:
```powershell
python "$PLUGIN\fullstack.py" hygiene --dry-run
python "$PLUGIN\fullstack.py" hygiene --max-age-days 14
```
Moves handoff files older than `max-age-days` safely into `~/.gemini/fullstack/handoffs/<slug>/old/` (using collision-safe naming).

---

## 5. Gemini Web App Planner Setup (One-Time)

To let **Gemini Web App** (`gemini.google.com`) read `projects/INDEX.md`, `snapshot.md`, and `runs/*.json` and write approved plans back:
1. Open **`gemini.google.com` → Customize → Skills**.
2. Upload `<plugin>/web-skills/fullstack-planner/SKILL.md`.
3. Enable the GitHub MCP connector (if available in Developer Mode for `1A-github`) or Google Workspace / Drive extension (`1B` fallback).

## Guardrails

- Never push `.env` files, API keys, tokens, private keys, or personal paths to GitHub Hub or Drive.
- Never commit binary files (`.pt`, `.ckpt`, `.safetensors`, `.blend`, `.png`, `.mp4`, `.zip`, `.parquet`) to the Hub repo; always route them to Drive `ML-Hub/`.
- Always verify secret-linting passes before confirming a sync.
