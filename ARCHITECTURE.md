# Architecture

This document explains the components and data flow through `pan-pilot`.

## Component overview

```
pan_pilot/
├── __main__.py        — Entry point: starts the FastAPI server
├── config.py          — Runtime constants (capture interval, model name, ports)
├── vision.py          — Webcam capture (OpenCV) + Ollama vision inference
├── recipe.py          — Recipe loader + state machine (typed step transitions)
├── voice.py           — Text-to-speech (macOS `say` subprocess)
├── orchestrator.py    — The main loop: capture → infer → advance → speak
└── server.py          — FastAPI app: live UI, MJPEG stream, state endpoints
```

## Data flow

```
1. Orchestrator captures a frame from the webcam every 3 seconds
   (3s matches realistic stovetop guidance cadence — actions are seconds-scale,
   not milliseconds-scale, and gives the on-device VLM time to infer.)

2. Frame is JPEG-encoded and sent to Ollama's HTTP API at localhost:11434
   (no network egress; the model runs on the same machine).

3. moondream classifies the frame against a structured schema:
       {"state": <one of the recipe-defined states>,
        "confidence": <float 0-1>,
        "notes": "<short free-text description>"}
   The "state" enum is injected per-step so the model only picks from the
   states relevant to the current step's expected_state set.

4. Recipe state machine evaluates the inference:
       - if state matches the current step's expected_state AND
         confidence ≥ threshold → advance to next step
       - if max_duration_seconds elapsed → advance with a "timeout" voice cue
       - else → stay on current step

5. On every step transition, voice.speak() runs the cue through `say`.

6. FastAPI server holds the latest frame + state in shared memory.
   The browser polls /api/state every 1 second and renders the current step,
   the latest classifier output, and the MJPEG webcam preview.
```

## Key design decisions

### Why moondream, not a larger model

Moondream is a 1.8B-parameter vision-language model purpose-built for edge deployment (1.7 GB on disk, ~3-5 sec per frame on M-series Macs at q4). For "what's in the pan right now," that's the right capability envelope — a 70B model would be slower without being meaningfully more accurate at this task. The model also fits the deployment target: edge-AI SoCs in the smart-appliance class can run quantized models in this size range, while a 7B+ VLM cannot.

### Why JSON-mode output

Ollama supports `format: "json"` which constrains the model to emit valid JSON. An explicit state enum is passed in the prompt so the model picks one of N known states rather than free-form describing the pan. This makes the output trivially parseable by the state machine and eliminates a class of "the model said 'somewhat done' but the parser expected 'done'" bugs.

### Why a recipe state machine, not just per-frame instructions

A real cook needs sequenced guidance: "flip now" only makes sense if the pan has been heating and the egg has been cooking. The state machine encodes that ordering — each step lists which visual states unlock the *next* step. This also makes adding new recipes a matter of writing a YAML file, not changing code.

### Why `say` for TTS, not a Python library

macOS ships `say` (a high-quality TTS binary) in `/usr/bin/say`. Spawning a subprocess per cue is simpler than wiring up `pyttsx3`, `gTTS`, or a model-based TTS — no audio drivers to configure, no extra dependencies, no model weights. On a non-Mac host this module would swap to `espeak-ng` or `pyttsx3`; the rest of the system is unchanged.

### Why 3-second polling, not real-time streaming

Real stovetops change on a seconds scale, not a frames-per-second scale. Watching at 3-second intervals is enough to catch state transitions (oil hot, egg whites set, edges crisping) and gives the VLM time to run inference without queueing up frames. Faster polling would burn CPU without improving guidance quality. This matches the cadence on-device cooking products actually run at.

### Why FastAPI + HTMX-style polling, not WebSockets

For a single-tenant ops UI, polling every 1 second is simpler than WebSocket lifecycle management and indistinguishable to the user. The state object is small (~200 bytes). MJPEG is served as a multipart HTTP stream — also no WebSocket needed.

## Things deliberately out of scope

- Multi-pan / multi-burner tracking (single pan only)
- Voice input (commands are click-only in the UI)
- Recipe parsing from free-form text (recipes are hand-authored YAML)
- Persistence (no database; state is in-memory per session)
- Real audio playback in the browser (TTS plays on the host, where the cook is)
- Production-grade fault tolerance — this is a demo, not appliance firmware
