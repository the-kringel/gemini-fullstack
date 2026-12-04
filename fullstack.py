#!/usr/bin/env python3
"""Thin executable CLI entrypoint for gemini-fullstack."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
