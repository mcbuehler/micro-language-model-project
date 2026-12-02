---
name: commit-after-each-change
description: "In this repo, commit to git after every change but never push"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 0e5c5ef3-bfeb-4f9c-a15d-249bd1a5fdef
  modified: 2026-12-02T14:16:04.722Z
---

Commit to git after each change I make, but don't push.

**Why:** User asked for this explicitly on 2026-12-02 while iterating on the Gradium TTS demo; they want a local history of each step without publishing it.

**How to apply:** After every completed change, `git add` the specific files and commit (with the attribution trailer). Never `git push`. Leave out `models/swen_28m.pth` (shows modified only because the LFS checkpoint replaced its pointer; git-lfs isn't installed), `__pycache__/` files, and `demo/.env` (holds API keys, gitignored).
