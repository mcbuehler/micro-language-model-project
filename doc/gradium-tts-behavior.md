---
name: gradium-tts-behavior
description: "Measured, undocumented behaviour of Gradium's TTS websocket (flush silence, waiting for context, loose text timestamps, connect cost)"
metadata:
  node_type: memory
  type: reference
  originSessionId: 0e5c5ef3-bfeb-4f9c-a15d-249bd1a5fdef
  modified: 2026-12-02T14:24:13.560Z
---

Gradium TTS: `wss://api.gradium.ai/api/speech/tts`, `x-api-key` header, `setup` first, `output_format: "pcm"` = 48 kHz s16 mono base64 in 80 ms chunks. Docs: https://docs.gradium.ai/api-reference/endpoint/tts-websocket. Default voice used: Marlowe `Bla6SbVMczYnOhfK`. User is on the paid tier (the docs' 1,500-chars/session free-tier limit doesn't apply).

Measured on 2026-12-02 (not in the docs):
- Without flush, Gradium waits for a lot of context before speaking: first audio came only after 19–39 words were sent (~1.2 s, i.e. after GPT-4o text arrived), even though 8 words were available at ~0.5 s.
- `<flush>` (sent as a text message) forces immediate speech but inserts ~1.2–2.3 s of silence at the flush point, even when the following text is already present.
- Its `text` messages (word timestamps) are unreliable for aligning audio: they can arrive after `flushed`, be ~0.4 s off, and group words across the flush point. Use audio RMS, not text timestamps.
- Synthesis runs ~2x faster than realtime once started, so no underruns after the start.
- Connection: ~140–160 ms = 3 round trips (~45 ms each) to a Paris server (`satellite-scw-par.gradium.ai`) via the sandbox proxy; TLS is not intercepted. `ready` ~1 RTT after setup.
- TTS of "Hmmm." returns 1.84 s with ~0.54 s voiced; trim the rest.

Related: [[voice-demo-handoff]].
