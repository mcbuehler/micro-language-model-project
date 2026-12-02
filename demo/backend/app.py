import os
import json
import time
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from dataclasses import dataclass
from typing import AsyncGenerator, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer
from openai import AsyncOpenAI
from websockets.asyncio.client import connect as ws_connect

from model.model_swen import SwenConfig, SwenForCausalLM

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


# -----------------------------
# Config
# -----------------------------

@dataclass
class DemoConfig:
    ckpt: str = os.getenv("SWEN_CKPT", "")
    tokenizer_path: str = os.getenv("SWEN_TOKENIZER", "")
    hidden_size: int = int(os.getenv("SWEN_HIDDEN_SIZE", "512"))
    num_layers: int = int(os.getenv("SWEN_NUM_LAYERS", "8"))
    heads: int = int(os.getenv("SWEN_HEADS", "8"))
    kv_heads: int = int(os.getenv("SWEN_KV_HEADS", "2"))
    intermediate_size: int = int(os.getenv("SWEN_INTERMEDIATE_SIZE", "1408"))
    rope_theta: float = float(os.getenv("SWEN_ROPE_THETA", "1000000.0"))
    rms_norm_eps: float = float(os.getenv("SWEN_RMS_NORM_EPS", "1e-5"))
    local_max_new_tokens: int = int(os.getenv("SWEN_LOCAL_MAX_NEW_TOKENS", "48"))
    local_temperature: float = float(os.getenv("SWEN_LOCAL_TEMPERATURE", "0.5"))
    local_top_p: float = float(os.getenv("SWEN_LOCAL_TOP_P", "0.9"))
    local_top_k: int = int(os.getenv("SWEN_LOCAL_TOP_K", "0"))
    prefix_words: int = int(os.getenv("SWEN_PREFIX_WORDS", "8"))
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    cloud_max_output_tokens: int = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "256"))
    cloud_system_prompt: str = os.getenv(
        "CLOUD_SYSTEM_PROMPT",
        "Continue the assistant reply naturally from the provided prefix. Do not repeat the prefix. Keep the tone coherent, directly answer the user, and produce a helpful continuation.",
    )
    gradium_api_key: str = os.getenv("GRADIUM_API_KEY", "")
    gradium_url: str = os.getenv("GRADIUM_TTS_URL", "wss://api.gradium.ai/api/speech/tts")
    gradium_model: str = os.getenv("GRADIUM_MODEL", "default")
    gradium_voice_id: str = os.getenv("GRADIUM_VOICE_ID", "Bla6SbVMczYnOhfK")
    # Force Gradium to speak the local prefix right away instead of waiting for more context.


CONFIG = DemoConfig()
app = FastAPI(title="Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: Dict[str, object] = {
    "device": None,
    "model": None,
    "tokenizer": None,
    "openai": None,
    "loaded": False,
}


# -----------------------------
# Helpers
# -----------------------------

def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def top_k_top_p_filtering(logits, top_k=0, top_p=1.0):
    logits = logits.clone()
    if top_k > 0:
        kth = torch.topk(logits, top_k).values[..., -1, None]
        logits[logits < kth] = -float("inf")
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs > top_p
        mask[..., 0] = False
        sorted_logits[mask] = -float("inf")
        logits[:] = -float("inf")
        logits.scatter_(0, sorted_idx, sorted_logits)
    return logits


def count_words(text: str) -> int:
    # ASCII-ish count, but also handles CJK blocks as non-whitespace segments.
    return len([x for x in text.strip().split() if x])


def build_input_ids(tokenizer, history, device):
    txt = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    return tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)


def load_model_and_tokenizer():
    if not CONFIG.ckpt or not CONFIG.tokenizer_path:
        raise RuntimeError("SWEN_CKPT and SWEN_TOKENIZER must be set.")

    device = choose_device()
    tokenizer = AutoTokenizer.from_pretrained(CONFIG.tokenizer_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = SwenConfig(
        vocab_size=len(tokenizer),
        hidden_size=CONFIG.hidden_size,
        num_hidden_layers=CONFIG.num_layers,
        num_attention_heads=CONFIG.heads,
        num_key_value_heads=CONFIG.kv_heads,
        intermediate_size=CONFIG.intermediate_size,
        rope_theta=CONFIG.rope_theta,
        rms_norm_eps=CONFIG.rms_norm_eps,
        flash_attn=False,
        bos_token_id=tokenizer.bos_token_id or 1,
        eos_token_id=tokenizer.eos_token_id or 2,
        max_position_embeddings=32768,
        inference_rope_scaling=False,
        dropout=0,
    )

    model = SwenForCausalLM(config).to(device).eval()
    raw = torch.load(CONFIG.ckpt, map_location="cpu")
    sd = raw["model"]
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)

    try:
        model.lm_head.weight = model.model.embed_tokens.weight
    except Exception:
        pass

    with torch.no_grad():
        dummy = tokenizer("hello", return_tensors="pt")["input_ids"].to(device)
        _ = model(dummy)

    STATE["device"] = device
    STATE["model"] = model
    STATE["tokenizer"] = tokenizer
    api_key = os.getenv("OPENAI_API_KEY")
    STATE["openai"] = AsyncOpenAI(api_key=api_key) if api_key else None
    STATE["loaded"] = True


@app.on_event("startup")
def startup_event():
    load_model_and_tokenizer()


# -----------------------------
# Generation
# -----------------------------
@torch.no_grad()
def generate_local_prefix(user_text: str, on_text=None):
    model = STATE["model"]
    tokenizer = STATE["tokenizer"]
    device = STATE["device"]

    history = [{"role": "user", "content": user_text}]
    input_ids = build_input_ids(tokenizer, history, device)
    cur = input_ids
    eos_id = tokenizer.eos_token_id
    generated_ids: List[int] = []
    last_text = ""

    t0 = time.perf_counter()
    for step in range(CONFIG.local_max_new_tokens):
        out = model(cur)
        logits = out.logits[0, -1, :]
        if CONFIG.local_temperature > 0:
            logits = logits / CONFIG.local_temperature
        logits = top_k_top_p_filtering(logits, top_k=CONFIG.local_top_k, top_p=CONFIG.local_top_p)
        probs = torch.softmax(logits, dim=-1)
        token = torch.multinomial(probs, 1).item()

        generated_ids.append(token)
        cur = torch.cat([cur, torch.tensor([[token]], device=device)], dim=1)
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
        last_text = decoded
        if on_text is not None:
            on_text(decoded)

        if count_words(decoded) >= CONFIG.prefix_words:
            break
        if token == eos_id:
            break
        if step == 0:
            first_token_ms = (time.perf_counter() - t0) * 1000
    else:
        first_token_ms = (time.perf_counter() - t0) * 1000

    if not generated_ids:
        raise RuntimeError("Local model produced no output.")

    if 'first_token_ms' not in locals():
        first_token_ms = (time.perf_counter() - t0) * 1000

    # Trim to exact first N words for UI and cloud continuation seed.
    words = last_text.strip().split()
    prefix_text = " ".join(words[: CONFIG.prefix_words]).strip()
    return {
        "prefix_text": prefix_text,
        "raw_local_text": last_text,
        "first_token_ms": first_token_ms,
        "local_words": len(words),
    }


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class WordChunker:
    """Buffers streamed text and releases only complete (whitespace-terminated) words."""

    def __init__(self):
        self.buf = ""

    def feed(self, text: str) -> List[str]:
        self.buf += text
        parts = self.buf.split()
        if not parts:
            return []
        if self.buf[-1].isspace():
            self.buf = ""
            return parts
        self.buf = parts[-1]
        return parts[:-1]

    def flush(self) -> List[str]:
        parts = self.buf.split()
        self.buf = ""
        return parts


class GradiumTTS:
    """One Gradium TTS websocket session per answer; local and cloud words share it."""

    def __init__(self, emit, log):
        self.emit = emit
        self.log = log
        self.ws = None
        self.reader: Optional[asyncio.Task] = None
        self.words_sent = 0
        self.first_audio = True

    async def start(self):
        if not CONFIG.gradium_api_key:
            raise RuntimeError("GRADIUM_API_KEY is not configured on the server.")
        await self.log("tts: connecting")
        self.ws = await ws_connect(CONFIG.gradium_url, additional_headers={"x-api-key": CONFIG.gradium_api_key})
        await self.ws.send(json.dumps({
            "type": "setup",
            "model_name": CONFIG.gradium_model,
            "voice_id": CONFIG.gradium_voice_id,
            "output_format": "pcm",
        }))
        await self.log("tts: connected, setup sent")
        self.reader = asyncio.create_task(self._read())

    async def send_word(self, word: str, source: str):
        await self.ws.send(json.dumps({"type": "text", "text": word}))
        self.words_sent += 1
        if self.words_sent == 1:
            await self.log(f"tts: first word sent ({source}): {word!r}")

    async def finish(self):
        await self.ws.send(json.dumps({"type": "end_of_stream"}))
        await self.log(f"tts: end_of_stream sent ({self.words_sent} words total)")
        await self.reader

    async def close(self):
        if self.reader is not None and not self.reader.done():
            self.reader.cancel()
        if self.ws is not None:
            await self.ws.close()

    async def _read(self):
        async for raw in self.ws:
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "audio":
                if self.first_audio:
                    self.first_audio = False
                    await self.log(f"tts: first audio chunk received ({self.words_sent} words sent so far)")
                await self.emit("audio", {"audio": msg["audio"], "start_s": msg.get("start_s"), "stop_s": msg.get("stop_s")})
            elif kind == "ready":
                await self.log(f"tts: ready (request_id={msg.get('request_id')}, sample_rate={msg.get('sample_rate')})")
            elif kind == "end_of_stream":
                await self.log("tts: end_of_stream received")
                return
            elif kind == "error":
                await self.emit("error", {"message": f"Gradium: {msg.get('message')} ({msg.get('code')})"})
                return


async def stream_cloud_continuation(user_text: str, prefix_text: str):
    client = STATE["openai"]
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not configured on the server.")

    prompt = (
        f"User question:\n{user_text}\n\n"
        f"Assistant prefix already shown to the user:\n{prefix_text}\n\n"
        "Write ONLY the continuation that should come after that prefix. "
        "Do not repeat the prefix. Start naturally from the next token onward."
    )

    stream = await client.responses.create(
        model=CONFIG.openai_model,
        input=[
            {"role": "system", "content": CONFIG.cloud_system_prompt},
            {"role": "user", "content": prompt},
        ],
        max_output_tokens=CONFIG.cloud_max_output_tokens,
        stream=True,
    )
    async for event in stream:
        if getattr(event, "type", "") == "response.output_text.delta":
            yield getattr(event, "delta", "") or ""


# -----------------------------
# API
# -----------------------------
class ChatRequest(BaseModel):
    message: str


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "loaded": STATE["loaded"],
        "openai_configured": STATE["openai"] is not None,
        "gradium_configured": bool(CONFIG.gradium_api_key),
        "prefix_words": CONFIG.prefix_words,
        "openai_model": CONFIG.openai_model,
    }


async def run_pipeline(msg: str, out: asyncio.Queue):
    t0 = time.perf_counter()

    def ms() -> float:
        return round((time.perf_counter() - t0) * 1000, 1)

    async def emit(event: str, data: dict):
        await out.put(sse_event(event, data))

    async def log(text: str):
        await emit("debug", {"t_ms": ms(), "msg": text})

    tts = GradiumTTS(emit, log)
    # Connect to Gradium while the local model is generating.
    tts_ready = asyncio.create_task(tts.start())

    try:
        # --- Local micro LM: stream words to UI and TTS as soon as they are complete.
        loop = asyncio.get_running_loop()
        local_q: asyncio.Queue = asyncio.Queue()

        def on_text(decoded: str):
            loop.call_soon_threadsafe(local_q.put_nowait, decoded)

        def run_local():
            try:
                return generate_local_prefix(msg, on_text)
            finally:
                loop.call_soon_threadsafe(local_q.put_nowait, None)

        await log("local: generation started")
        local_task = asyncio.create_task(asyncio.to_thread(run_local))
        shown = ""
        tts_words: List[str] = []
        while (decoded := await local_q.get()) is not None:
            if not shown:
                await log("local: first token")
            delta = decoded[len(shown):] if decoded.startswith(shown) else ""
            shown = decoded
            if delta:
                await emit("local_delta", {"text": delta})
            complete = decoded.split() if decoded[-1:].isspace() else decoded.split()[:-1]
            for word in complete[len(tts_words):CONFIG.prefix_words]:
                tts_words.append(word)
                await tts_ready
                await tts.send_word(word, "local")
        local = await local_task
        await log(f"local: done ({local['local_words']} words)")

        await emit("meta", {
            "first_token_ms": round(local["first_token_ms"], 2),
            "raw_local_text": local["raw_local_text"],
            "prefix_words": CONFIG.prefix_words,
            "cloud_model": CONFIG.openai_model,
        })
        await emit("local_prefix", {"text": local["prefix_text"]})

        # The last prefix word was still open while streaming; send whatever is left.
        await tts_ready
        for word in local["prefix_text"].split()[len(tts_words):]:
            await tts.send_word(word, "local")

        # --- Cloud LLM: continue the same TTS session.
        await log("cloud: request sent")
        chunker = WordChunker()
        full = ""
        cloud_started = time.perf_counter()
        async for delta in stream_cloud_continuation(msg, local["prefix_text"]):
            if not full:
                await log("cloud: first delta")
            full += delta
            await emit("cloud_delta", {"text": delta})
            for word in chunker.feed(delta):
                await tts.send_word(word, "cloud")
        for word in chunker.flush():
            await tts.send_word(word, "cloud")
        await log("cloud: done")
        await emit("done", {
            "cloud_text": full,
            "cloud_latency_ms": int((time.perf_counter() - cloud_started) * 1000),
        })

        await tts.finish()
    except Exception as e:
        await emit("error", {"message": str(e)})
    finally:
        tts_ready.cancel()
        await tts.close()
        await out.put(None)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="message is empty")

    out: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(run_pipeline(msg, out))

    async def event_gen():
        try:
            while (chunk := await out.get()) is not None:
                yield chunk
        finally:
            task.cancel()

    return StreamingResponse(event_gen(), media_type="text/event-stream")
