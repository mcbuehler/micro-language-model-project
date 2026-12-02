> [!NOTE]
> **Added in this fork:** spoken answers via [Gradium](https://gradium.ai) text-to-speech. The local and cloud model's words share one voice stream, a pre-rendered "Hmmm." covers the startup delay, and the demo UI now has a Stop button and a timing console. See [Voice output](#voice-output).

# Micro Language Models Enable Instant Responses

# 🎉 We have been accepted to EMNLP 2026 main conference!
This is the official repo for our paper **Micro Language Models Enable Instant Responses**.

For more information, please refer to our [paper](https://arxiv.org/abs/2604.19642).

[![Hits](https://hits.sh/github.com/Sensente/micro_language_model_swen_project.svg?view=total&label=visitors)](https://hits.sh/github.com/Sensente/micro_language_model_swen_project/)

# Demo

Our demo shows the local `micro lm (Swen)` generating the first `8` words, followed by `gpt-4o`, which completes the response from that prefix.

![Demo](./assets/figures/demo.gif)

<!-- <img src="./assets/figures/demo.gif" width="800" /> -->

# Model details

The model shown in the demo is our `28M` version model with 512 `hidden_size` and 8 `layers`.

## Model Checkpoint

Swen-28M is available on the Hugging Face Hub:

- [Sensente/Swen-28M](https://huggingface.co/Sensente/Swen-28M)

The Hugging Face release is validated with Transformers 4.x and can be loaded
using `AutoModelForCausalLM` with `trust_remote_code=True`.

# Run the demo

## Setup

Create and activate your environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Copy env template:

```bash
cp .env.example .env
```

Then edit `.env` and fill in:

- `SWEN_CKPT`
- `SWEN_TOKENIZER`
- `OPENAI_API_KEY`
- `GRADIUM_API_KEY` (voice output via [Gradium](https://gradium.ai) TTS)

Load environment variables:

```bash
export $(grep -v '^#' .env | xargs)
```

## Run backend

From the repo root where `model/model_swen.py` is importable:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8888 --reload
```

## Run frontend

In another terminal:

```bash
cd frontend
python -m http.server 3001
```

Open:

```text
http://127.0.0.1:3001
```

## How the continuation works

The backend first runs local decoding until it reaches at least 8 words. It then:

- shows that prefix immediately in the UI
- asks the model on the cloud to **continue after that prefix without repeating it**

## Voice output

Every answer is spoken through one Gradium TTS websocket session. The backend sends each
local word to Gradium as soon as it is complete, then appends the cloud model's words to the
same session, so the voice continues without a seam at the handoff. Audio is streamed to the
browser as 48 kHz PCM inside the SSE stream and scheduled gaplessly with Web Audio. The debug
console in the UI logs timings for each stage (time to first audio, cloud latency, audio underruns).

While the answer's audio is being prepared, the browser immediately plays a short gap filler
("Hmmm.", `demo/frontend/filler.wav`), rendered once with the same voice. To regenerate it after
changing the voice, or with different text, run from `demo/`:

```bash
python make_filler.py "Hmmm."
```


# Citation
If you use this codebase, or our idea inspires your work, welcome cite:

```bibtex
@inproceedings{cheng2026micro,
  title={Micro Language Models Enable Instant Responses},
  author={Cheng, Wen and Chen, Tuochao and Helwani, Karim and Srinivasan, Sriram and Zettlemoyer, Luke and Gollakota, Shyamnath},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  pages={3240--3264},
  year={2026}
}
