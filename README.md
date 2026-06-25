# pan-pilot

**Real-time, on-device cooking guidance.** A webcam watches the stovetop, a small vision model on the same machine classifies what's happening in the pan, a recipe state machine advances when the visual state matches the next step, and a text-to-speech voice tells the cook when to flip, lower heat, or plate. Runs fully offline — no cloud calls, no API keys.

## What this demonstrates

| Concept | Where it shows up |
|---|---|
| **On-device vision inference** | `pan_pilot.vision` calls Ollama-hosted `moondream` (1.8B param vision model, ~1.7 GB) |
| **Structured output from a small VLM** | Vision model returns typed JSON (`state`, `confidence`, `notes`) — not free-form text |
| **Recipe state machine** | `pan_pilot.recipe` — typed step transitions driven by visual state + timer fallbacks |
| **Real-time orchestration** | `pan_pilot.orchestrator` — capture → infer → advance state → speak → repeat at ~0.3 Hz |
| **Spoken guidance** | `pan_pilot.voice` — macOS-native TTS; no audio dependencies |
| **Live web UI** | `pan_pilot.server` — FastAPI + HTMX polling, MJPEG webcam preview |

## Architecture

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the full diagram and design tradeoffs. Quick sketch:

```
┌─────────────────────────────────────────────────────────────────────┐
│                       Orchestrator (main loop)                       │
│                                                                      │
│  ┌──────────────┐   ┌──────────────────┐   ┌─────────────────────┐  │
│  │ Webcam       │──▶│ Ollama / moondream│──▶│ Recipe state machine│  │
│  │ (OpenCV)     │   │ (on-device VLM)   │   │ (Python)            │  │
│  └──────────────┘   └──────────────────┘   └─────────┬───────────┘  │
│                                                       │              │
│                                ┌──────────────────────┤              │
│                                ▼                      ▼              │
│                       ┌─────────────────┐   ┌──────────────────┐    │
│                       │ TTS (`say`)     │   │ FastAPI UI       │    │
│                       │ — voice cues    │   │ — live state +   │    │
│                       │                 │   │   MJPEG preview  │    │
│                       └─────────────────┘   └──────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

## Running it locally

**Prerequisites:** macOS (TTS uses the built-in `say` command), Python 3.10+, [Ollama](https://ollama.com), a webcam.

```bash
# 1. Install Ollama + pull the vision model (~1.7 GB)
brew install ollama
ollama serve &                    # start the model server
ollama pull moondream             # 1.8B-param vision model

# 2. Set up the Python project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Run pan-pilot
python -m pan_pilot

# 4. Open http://localhost:8000 in a browser
```

Click **Start** on the dashboard, pick the sample recipe (`Fried egg, over-easy`), and start cooking. The app speaks each step's voice cue as it advances; the UI shows the current step, the live camera view, and the latest classifier output.

## Running tests

```bash
pip install -r requirements.txt
pytest
```

State-machine tests don't require Ollama or a webcam.

## Why on-device

Cloud-vision APIs (Claude Vision, GPT-4o) are easy to prototype against but unsuitable for production cooking-guidance hardware: the latency is too high (per-frame round-trips), the dependency on connectivity is wrong for an appliance, and the per-cook cost adds up. `pan-pilot` runs the same loop architecture a real device would ship — webcam → on-device VLM → state machine → voice — on a laptop, using a model small enough to fit on edge hardware.
