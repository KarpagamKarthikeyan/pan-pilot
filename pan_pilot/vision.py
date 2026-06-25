"""Webcam capture + on-device vision inference via Ollama."""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

import cv2
import requests

from pan_pilot import config

logger = logging.getLogger(__name__)


@dataclass
class Inference:
    """Structured output from the vision model."""

    state: str
    confidence: float
    notes: str
    raw: str = ""
    timestamp: float = field(default_factory=time.time)


class Webcam:
    """Thread-safe webcam wrapper. Holds a single `VideoCapture` open and
    returns the most-recently-grabbed frame on demand. Calls to `read_jpeg`
    are non-blocking; the capture thread runs at ~10 FPS so frames are
    always fresh when the orchestrator asks for one.
    """

    def __init__(self, device_index: int = 0) -> None:
        self._cap = cv2.VideoCapture(device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open webcam (device {device_index})")
        self._latest_jpeg: Optional[bytes] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
            if ok2:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
            time.sleep(0.1)

    def read_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._cap.release()


def classify(jpeg_bytes: bytes, allowed_states: Iterable[str]) -> Optional[Inference]:
    """Run the vision model on a JPEG frame. Returns None on inference failure.

    The prompt constrains the model to choose one of `allowed_states` — this
    is what makes the output reliably machine-parseable. It also requests a
    confidence score and a short free-text note for the UI.
    """
    states = list(allowed_states)
    prompt = (
        "You are watching a stovetop pan during cooking. Look at the image and "
        "describe what you see in the pan. Then choose the single state from "
        "this list that best matches what is happening:\n"
        f"  {states}\n\n"
        "Respond with strict JSON only, no prose around it, in this exact shape:\n"
        '  {"state": "<one of the listed states>",\n'
        '   "confidence": <number from 0.0 to 1.0>,\n'
        '   "notes": "<one short sentence describing what you see>"}'
    )

    payload = {
        "model": config.VISION_MODEL,
        "prompt": prompt,
        "images": [base64.b64encode(jpeg_bytes).decode("ascii")],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    try:
        resp = requests.post(
            f"{config.OLLAMA_HOST}/api/generate",
            json=payload,
            timeout=config.INFERENCE_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("vision inference HTTP error: %s", exc)
        return None

    raw = resp.json().get("response", "")
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        logger.warning("vision model emitted non-JSON: %r", raw[:200])
        return None

    state = str(parsed.get("state", "")).strip()
    if state not in states:
        # Map unknown labels to a sentinel so the state machine can ignore.
        logger.debug("model picked unlisted state %r; allowed=%s", state, states)
        state = "unknown"

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    return Inference(
        state=state,
        confidence=max(0.0, min(1.0, confidence)),
        notes=str(parsed.get("notes", ""))[:200],
        raw=raw,
    )
