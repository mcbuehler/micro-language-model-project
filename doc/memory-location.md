---
name: memory-location
description: Project memory lives only in the repo's doc/ folder and is committed; never write memory anywhere else
metadata:
  type: feedback
---

All memory for this project lives in `doc/` inside the repo (index: `doc/MEMORY.md`), and memory changes are committed like any other change (see [[commit-after-each-change]]). Never write memory to the default Claude memory directory or anywhere else.

**Why:** User asked on 2026-12-02 to move the handoff memory into the repo and "don't write memory anywhere else", so it is versioned alongside the code.

**How to apply:** Read `doc/MEMORY.md` at the start of work on this repo. Add or update memory files in `doc/` (same frontmatter format, one fact per file, `[[name]]` links), add a one-line pointer to `doc/MEMORY.md`, then commit.
