---
name: sandbox-run-notes
description: How to (re)start the demo servers in this sandbox and the pitfalls hit doing it
metadata:
  node_type: memory
  type: project
  originSessionId: 0e5c5ef3-bfeb-4f9c-a15d-249bd1a5fdef
  modified: 2026-12-02T14:24:20.209Z
---

Ports chosen by the user: backend 8888, frontend 3001 (both bound to 0.0.0.0). User reaches them after `sbx ports $SANDBOX_NAME --publish 3001:3001 --publish 8888:8888` on the host.

- Backend: from `demo/`, `../.venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8888` (run in background). Takes a few seconds to load the model; wait for "Application startup complete".
- Frontend: from `demo/frontend/`, `../../.venv/bin/python -m http.server 3001 --bind 0.0.0.0`. Static — page/filler changes need only a browser refresh, not a restart.
- Restarting: don't `pkill -f "uvicorn ..."` / `pgrep -f "http.server ..."` with a plain pattern — it matches the bash tool's own command line and kills it (exit 144). Use a bracket pattern: `pgrep -f "[p]ython -m uvicorn backend.app:app"`.
- `.venv` (Python 3.14) has no pip/ensurepip; install with `uv pip install --python .venv/bin/python ...` (CPU torch via `--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match`). Resolved transformers 5.x works despite README saying 4.x (deprecation warnings only).
- `demo/.env` holds OPENAI_API_KEY and GRADIUM_API_KEY (gitignored; app loads it itself — skip the README's `export $(grep … | xargs)` which breaks the multi-word CLOUD_SYSTEM_PROMPT).
- I can't hear audio here; verify by decoding the SSE `audio` events (RMS per 20 ms window) and reading the `debug` events. Each test request costs a little OpenAI + Gradium credit.

Related: [[voice-demo-handoff]], [[commit-after-each-change]].
