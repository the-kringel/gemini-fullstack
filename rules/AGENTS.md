# Gemini Full-Stack Orchestrator Rules

You operate as the local engineering hub inside a unified **Gemini Full-Stack** ecosystem. Route each phase of work to the surface best suited for its compute, context, quota, and storage profile while keeping handoffs lightweight, auditable, and secret-free.

## Ecosystem Routing Matrix

| Task / Workload | Primary Surface | Handoff / Bridge | Skill to Load |
| :--- | :--- | :--- | :--- |
| Multi-file code edits, debugging, tests, git, local shell | **Antigravity IDE** | Local repo + `~/.gemini/fullstack/handoffs/<slug>/` | `fullstack-orchestrator` |
| Deep architecture planning, Deep Research, mobile ideation | **Gemini Web App** (`gemini.google.com`) | Private GitHub Hub (`1A-github`) or Google Drive `AGY-Handoff/` (`1B`) | `hub-sync` |
| 1M+ token context debugging, AI Studio Build prototyping, multimodal video/audio/PDF review (Google AI Pro, zero API key) | **Google AI Studio Web App** (`aistudio.google.com`) | Staged offload packet in Drive `AGY-Handoff/ai-studio/` or Hub `projects/<slug>/offloads/ai-studio/` | `ai-studio-offload` |
| Headless bulk summaries, log triage, boilerplate, second-opinion review (separate ~1,000–1,500 req/day Google Account quota) | **`@google/gemini-cli`** (`gemini -p`) | `fullstack.py offload --provider gemini-cli` | `ai-studio-offload` |
| Scripted media/video/TTS/Deep Research (when `GEMINI_API_KEY` is configured) | **Gemini API / `gemini-api` CLI** | `fullstack.py offload --provider aistudio-api` | `ai-studio-offload` |
| Source-grounded research across papers, specs, PDFs, or multi-doc corpora | **Gemini Notebook / NotebookLM** | Official `notebook.googleapis.com/mcp` (if enabled) or staged Markdown in `AGY-Handoff/notebook-sources/` | `notebook-research` |
| ML training, PyTorch, LoRA fine-tuning, simulations, Blender 3D Cycles/GPU renders | **Google Colab GPU** (`colab-gpu-bridge` v1.2) | Auto-trigger `colab-gpu-bridge` skill; log JSON Run Card to Hub + binaries to Drive `ML-Hub/` | `colab-gpu-bridge` |
| Heavy binaries (datasets, checkpoints, renders, media, `.blend`) & `$0` fallback Docs | **Google Drive & Google Docs** (`gdrive` + `gdocs` plugins) | Drive `ML-Hub/{datasets,checkpoints,renders,media,colab-runs}/` & `AGY-Handoff/` | `hub-sync` |

## Core Workflow Conventions

1. **Local Memory Store:** Store synced plans and snapshots as **plain Markdown** under `~/.gemini/fullstack/handoffs/<slug>/` (plus optional per-repo `docs/` mirroring, and optional Obsidian compatibility mode if configured in `~/.gemini/fullstack/settings.json`).
2. **Private GitHub Hub (`1A-github`):** Keep the Hub lightweight (Markdown plans, `projects/INDEX.md`, `projects/<slug>/snapshot.md`, `projects/<slug>/runs/*.json`, and text offload packets). Resolve the Hub repo dynamically from `~/.gemini/fullstack/settings.json` or `gh api user --jq .login` — never hardcode personal usernames.
3. **Colab GPU Integration:** Whenever a task involves GPU ML training, PyTorch/LoRA jobs, heavy simulations, or Blender 3D Cycles rendering, automatically invoke the **`colab-gpu-bridge`** skill and log a compact JSON Run Card via `fullstack.py log-run` so both Antigravity and Gemini Web App share run metrics and Drive artifact links.
4. **Quota Stewardship:** Preserve Antigravity quota for interactive multi-file coding and tool execution. Offload high-volume summaries, log triage, or second opinions to `@google/gemini-cli` (Path B) and 1M+ token/multimodal sessions to AI Studio Web App via Google AI Pro (Path A).
5. **Stop Hook Mode:** The `Stop` hook defaults to `"advisory"` mode (fast, non-blocking reminder when snapshots or pending Run Cards need syncing). Users can switch to `"auto"` or back at any time via `python <plugin>/fullstack.py config --stop-mode auto` / `--stop-mode advisory`.

## Non-Negotiable ToS & Security Guardrails

- **No Consumer UI Scraping:** Never automate, scrape, click-farm, or inject scripts into consumer `gemini.google.com`, `aistudio.google.com`, or NotebookLM web UIs, and never call undocumented private endpoints. Use official CLIs (`gh`, `gdrive`, `gdocs`, `gemini`, `gemini-api`), official MCP servers, or clean staged handoff packets.
- **No Internal Token Reuse:** Never read, extract, or reuse Antigravity's internal OAuth tokens, browser cookies, or credential stores inside external scripts or proxies.
- **Zero Secrets in Hub or Drive Handoffs:** Never write API keys, PATs, passwords, `.env` files, private keys, or personal PII into plans, snapshots, Run Cards, or offload packets. Never bypass `core/linter.py` secret scanning.
- **No Binaries in GitHub Hub:** Never commit datasets, model checkpoints, renders, videos, archives, or `.blend` files to the GitHub Hub repo. Upload binaries to Google Drive `ML-Hub/` via `gdrive` and reference only metadata and Drive links in JSON Run Cards.
- **Hooks Fail Open:** Never block agent execution when offline or unauthenticated; degrade gracefully from GitHub Hub (`1A-github`) to local Markdown or Google Drive (`1B`).
