---
name: ai-studio-offload
description: >-
  Offload heavy context debugging (1M+ tokens), AI Studio Build prototyping, multimodal video/audio/PDF analysis,
  headless bulk summaries, log triage, boilerplate, second-opinion reviews, or scripted media/Deep Research across
  three compliant paths: Path A (AI Studio Web App with Google AI Pro, zero API key), Path B (@google/gemini-cli separate daily quota),
  and Path C (optional Gemini API / gemini-api CLI when GEMINI_API_KEY is configured).
---

# AI Studio & Quota-Pool Offload

Preserve Antigravity quota for interactive multi-file coding and tool execution by routing specialized or high-volume tasks to the right Google AI offload path.

## Three Compliant Offload Paths

| Path | Provider Flag | Auth / Billing | Best Workloads |
| :--- | :--- | :--- | :--- |
| **Path A: AI Studio Web App (Google AI Pro)** | `--provider aistudio-web` | **Zero API key needed!** Uses your Google AI Pro subscription directly at `aistudio.google.com` | 1M+ token full-repo/log debugging, **AI Studio Build** interactive web/UI prototyping, multimodal video/audio/long-PDF analysis |
| **Path B: `@google/gemini-cli`** | `--provider gemini-cli` | Separate Google Account quota (~1,000–1,500 req/day) via `gemini` login | Headless bulk summaries, CI/test log triage, boilerplate generation, structured JSON extraction, second-opinion code/security review |
| **Path C: Optional Gemini API / `gemini-api` CLI** | `--provider aistudio-api` | Optional `GEMINI_API_KEY` (activated automatically if present) | Scripted batch pipelines, image/video/TTS/music generation, automated Deep Research |

Run `python "$PLUGIN\fullstack.py" doctor` first to see which pools are ready on this machine.

---

## Path A: AI Studio Web App + Google AI Pro (`aistudio-web`, Zero API Key)

Use Path A whenever you need **1M+ token context**, **AI Studio Build**, or **multimodal video/audio/PDF inspection** without paying per-token API fees.

### Step 1 — Stage a Clean, Self-Contained Offload Packet
```powershell
$PLUGIN = "$HOME\.gemini\config\plugins\gemini-fullstack"
python "$PLUGIN\fullstack.py" offload `
  --provider aistudio-web `
  --project <slug> `
  --task-type debug `
  --prompt "Analyze these logs and module files to find the race condition..." `
  --input src\worker.py `
  --input logs\crash.txt `
  --push-to-hub
```
What this does automatically:
- Scans your prompt and every attached context file with `core/linter.py` (`scan_secrets`) so zero secrets or `.env` values leave your machine.
- Bundles a clean, self-contained Markdown packet in `~/.gemini/fullstack/offloads/<slug>/`.
- Optionally pushes the packet to:
  - **Google Drive** (`AGY-Handoff/ai-studio/<slug>/`) via the `gdrive` plugin (ideal — AI Studio Web imports straight from Google Drive!), and/or
  - **Private GitHub Hub** (`projects/<slug>/offloads/ai-studio/`).

### Step 2 — Run Interactively in AI Studio Web (`aistudio.google.com`)
1. Give the user the staged packet location (Drive folder `AGY-Handoff/ai-studio/` or local/Hub file path) and a ready-to-paste prompt header.
2. User opens [Google AI Studio](https://aistudio.google.com/), loads the packet (and any large video/audio/PDF files from Google Drive), runs the 1M+ token analysis or **AI Studio Build** prototype, and saves the output back to:
   - Google Drive `AGY-Handoff/ai-studio/<slug>/` (e.g., as Markdown or Google Doc), OR
   - Private GitHub Hub `projects/<slug>/offloads/ai-studio/` (or `projects/<slug>/inbox/` if it is an approved implementation plan).

### Step 3 — Pull & Integrate Back in Antigravity
1. Read the returned result (from Drive via `gdrive`/`gdocs` or from GitHub Hub via `fullstack.py pull`).
2. Apply verified edits locally in Antigravity and run your local test suite.
3. Log significant findings with `fullstack.py log-run --kind offload` (or update `snapshot.md`).

> **ToS Rule:** Never scrape, script, or inject automation into the `aistudio.google.com` consumer web UI. Always stage clean packets and hand off cleanly to the user.

---

## Path B: `@google/gemini-cli` (`gemini-cli`, Separate ~1,000–1,500 req/day Quota)

Use Path B for **headless, fast, automated offloads** that shouldn't burn Antigravity quota (log triage, bulk file summaries, commit/PR digests, boilerplate drafts, or independent second-opinion reviews).

### One-Time Setup
```powershell
npm install -g @google/gemini-cli
gemini   # Sign in once with your Google account
```

### Headless JSON Offload
```powershell
python "$PLUGIN\fullstack.py" offload `
  --provider gemini-cli `
  --project <slug> `
  --task-type review `
  --prompt "Review these diffs for edge cases, race conditions, and missing tests. Return JSON." `
  --input diff.patch
```
- Runs `gemini -p "..." --output-format json` headlessly.
- Records daily pool usage in `~/.gemini/fullstack/quota_ledger.json` against your configured soft cap.
- Supports `--dry-run` to preview the exact command and payload size before execution.
- Use `--provider auto` to let `core/offloader.py` select the optimal pool automatically based on task type and detected availability.

---

## Path C: Optional Gemini API / `gemini-api` CLI (`aistudio-api`)

If `GEMINI_API_KEY` is configured in your environment, Path C unlocks fully scripted multimodal/media workflows:
- Use `python "$PLUGIN\fullstack.py" offload --provider aistudio-api ...` for structured programmatic calls, OR
- Load the installed **`gemini-api-cli`** skill for scripted media generation (images, video, TTS, music), YouTube/media transcription, and background Deep Research.
- Never hardcode `GEMINI_API_KEY` into scripts, plans, snapshots, or git repositories.

---

## Cross-Tool Handoff Tips

- **Prototyped a model or pipeline in AI Studio that now needs GPU training or Blender rendering?** Automatically hand off to the **`colab-gpu-bridge`** skill (v1.2) and persist checkpoints/renders to Drive `ML-Hub/`.
- **Need multi-document citation synthesis across PDFs and specs?** Load the **`notebook-research`** skill to stage packets into `AGY-Handoff/notebook-sources/` or query the optional Notebook MCP.
