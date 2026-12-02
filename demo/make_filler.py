"""Render the gap filler ("Hmmm.") once with the demo's Gradium voice and save it for the frontend.

The browser plays frontend/filler.wav right after the click, while the answer's audio is still
being prepared. Re-run this after changing GRADIUM_VOICE_ID or the filler text:

    python make_filler.py [text]
"""
import array
import asyncio
import base64
import json
import math
import os
import sys
import wave
from pathlib import Path

from dotenv import load_dotenv
from websockets.asyncio.client import connect

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

SAMPLE_RATE = 48000  # Gradium "pcm": 48 kHz, 16-bit signed, mono
WIN = 960  # 20 ms


async def synthesize(text: str) -> array.array:
    ws = await connect(
        os.getenv("GRADIUM_TTS_URL", "wss://api.gradium.ai/api/speech/tts"),
        additional_headers={"x-api-key": os.environ["GRADIUM_API_KEY"]},
    )
    await ws.send(json.dumps({
        "type": "setup",
        "model_name": os.getenv("GRADIUM_MODEL", "default"),
        "voice_id": os.getenv("GRADIUM_VOICE_ID", "Bla6SbVMczYnOhfK"),
        "output_format": "pcm",
    }))
    await ws.send(json.dumps({"type": "text", "text": text}))
    await ws.send(json.dumps({"type": "end_of_stream"}))
    pcm = array.array("h")
    async for raw in ws:
        msg = json.loads(raw)
        if msg.get("type") == "audio":
            pcm.extend(array.array("h", base64.b64decode(msg["audio"])))
        elif msg.get("type") == "error":
            raise RuntimeError(f"Gradium: {msg.get('message')} ({msg.get('code')})")
        elif msg.get("type") == "end_of_stream":
            break
    await ws.close()
    return pcm


def trim(pcm: array.array) -> array.array:
    """Keep only the voiced part (plus a little margin) and fade out the tail to avoid a click."""
    voiced = [
        i for i in range(0, len(pcm) - WIN, WIN)
        if math.sqrt(sum(x * x for x in pcm[i:i + WIN]) / WIN) > 300
    ]
    if not voiced:
        raise RuntimeError("Gradium returned no audible filler")
    clip = pcm[max(0, voiced[0] - 2 * WIN):min(len(pcm), voiced[-1] + 4 * WIN)]
    fade = min(len(clip), 2 * WIN)
    for k in range(fade):
        j = len(clip) - fade + k
        clip[j] = int(clip[j] * (1 - k / fade))
    return clip


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Hmmm."
    clip = trim(asyncio.run(synthesize(text)))
    out = ROOT_DIR / "frontend" / "filler.wav"
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(clip.tobytes())
    print(f"wrote {out} ({len(clip) / SAMPLE_RATE * 1000:.0f} ms, {text!r})")


if __name__ == "__main__":
    main()
