---
name: voice-demo-handoff
description: "State of the Swen + GPT-4o + Gradium TTS voice demo as of 2026-12-02 — what works, decisions taken, and open ideas"
metadata:
  node_type: memory
  type: project
  originSessionId: 0e5c5ef3-bfeb-4f9c-a15d-249bd1a5fdef
  modified: 2026-12-02T14:24:07.030Z
---

As of 2026-12-02 the demo works end to end and the user is happy with it ("it's working fine now"). Committed locally as 5b325a0 (not pushed, see [[commit-after-each-change]]).

Pipeline: Swen-28M streams the first 8 words → GPT-4o continues → all words go into ONE Gradium TTS websocket session (so no voice seam at the handoff) → 48 kHz PCM forwarded inside the SSE stream → browser plays gaplessly. A pre-rendered "Hmmm." (`demo/frontend/filler.wav`, 560 ms, made once by `demo/make_filler.py`, no per-request cloud call) plays instantly on click. Stop button and a console-style debug box with per-stage timings exist.

Decisions taken (don't redo without asking):
- No `<flush>` after the prefix. It was tried and removed: it makes the voice start ~0.6 s instead of ~1.2 s, but Gradium pads ~1.5 s of silence at the flush point; a silence-cutting workaround was built and then dropped in favour of the filler. See [[gradium-tts-behavior]].
- User decided to keep GPT-4o / OpenAI Responses API as the cloud LLM (switching considerations were discussed and declined).
- No fallback when Gradium is unconfigured — it's a quick feel test.

Remaining known gap: ~0.6–0.7 s silence between the filler and the answer (answer audio arrives ~1.15–1.26 s after request, because Gradium waits for GPT-4o text). User accepted this. Options offered but not done: longer filler text (`python make_filler.py "Hmmm, let me think."`), a second filler after 600 ms.

Other open ideas, not requested:
- Swen's 8th word can be cut mid-word ("phenomen") and is then spoken; fix = generate until a 9th word starts, keep 8 complete words.
- Pre-warming the Gradium connection at page load saves ~3 RTTs (~140 ms) but currently gains nothing (hidden behind Swen's ~480 ms).
- `CLOUD_SYSTEM_PROMPT` doesn't ask for plain spoken text; GPT-4o emits Markdown that Gradium reads.

Running it: see [[sandbox-run-notes]].
