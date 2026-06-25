"""Main loop: capture → infer → tick state machine → speak."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

from pan_pilot import config, voice
from pan_pilot.recipe import Recipe, RecipeRunner, Status
from pan_pilot.vision import Inference, Webcam, classify

logger = logging.getLogger(__name__)


class Orchestrator:
    """Owns the webcam and the active recipe run. Thread-safe accessors
    for the FastAPI server to read."""

    def __init__(self) -> None:
        self._webcam: Optional[Webcam] = None
        self._runner: Optional[RecipeRunner] = None
        self._last_inference: Optional[Inference] = None
        self._lock = threading.Lock()
        self._loop_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # ---- Lifecycle ----------------------------------------------------

    def start(self, recipe: Recipe) -> None:
        with self._lock:
            if self._webcam is None:
                self._webcam = Webcam(device_index=0)
            self._runner = RecipeRunner(recipe, config.MIN_CONFIDENCE_TO_ADVANCE)
            cue = self._runner.start()
            if cue:
                voice.speak(cue)
            self._stop.clear()
            if self._loop_thread is None or not self._loop_thread.is_alive():
                self._loop_thread = threading.Thread(target=self._loop, daemon=True)
                self._loop_thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            if self._runner is not None:
                self._runner.stop()
                voice.speak("Stopped.")
            if self._webcam is not None:
                self._webcam.close()
                self._webcam = None
            self._loop_thread = None

    # ---- Read-only views for the HTTP layer ---------------------------

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._webcam.read_jpeg() if self._webcam else None

    def snapshot(self) -> dict:
        with self._lock:
            if self._runner is None:
                return {"status": "idle", "recipe": None, "step": None, "last_inference": None, "history": []}
            state = self._runner.state
            step = self._runner.current_step
            return {
                "status": state.status.value,
                "recipe": {"name": self._runner.recipe.name, "description": self._runner.recipe.description, "total_steps": len(self._runner.recipe.steps)},
                "step": (
                    None
                    if step is None
                    else {
                        "index": state.step_index,
                        "id": step.id,
                        "instruction": step.instruction,
                        "expected_states": step.expected_states,
                        "elapsed_seconds": int(time.time() - state.step_entered_at),
                        "max_duration_seconds": step.max_duration_seconds,
                    }
                ),
                "last_inference": (
                    None
                    if self._last_inference is None
                    else {
                        "state": self._last_inference.state,
                        "confidence": round(self._last_inference.confidence, 2),
                        "notes": self._last_inference.notes,
                        "age_seconds": int(time.time() - self._last_inference.timestamp),
                    }
                ),
                "last_event": state.last_event,
                "history": state.history[-12:],
            }

    # ---- Internal loop ------------------------------------------------

    def _loop(self) -> None:
        logger.info("orchestrator loop started")
        while not self._stop.is_set():
            time.sleep(config.CAPTURE_INTERVAL_SECONDS)
            with self._lock:
                if self._runner is None or self._runner.state.status is not Status.RUNNING:
                    continue
                if self._webcam is None:
                    continue
                jpeg = self._webcam.read_jpeg()
                allowed = self._runner.recipe.all_states

            if jpeg is None:
                continue

            inference = classify(jpeg, allowed)
            if inference is None:
                continue

            with self._lock:
                self._last_inference = inference
                if self._runner is None:
                    continue
                cue = self._runner.tick(inference.state, inference.confidence, inference.notes)

            if cue:
                voice.speak(cue)

        logger.info("orchestrator loop exited")
