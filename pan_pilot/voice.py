"""Spoken cues via the macOS `say` command.

`say` runs the system's high-quality TTS engine and blocks until the
utterance finishes. Each cue runs in a daemon thread so the orchestrator
loop continues while the host speaks.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading

logger = logging.getLogger(__name__)

_SAY_BIN = shutil.which("say")


def _speak_blocking(text: str) -> None:
    if _SAY_BIN is None:
        logger.warning("`say` binary not found; would have spoken: %s", text)
        return
    try:
        subprocess.run([_SAY_BIN, text], check=False, timeout=30)
    except subprocess.TimeoutExpired:
        logger.warning("TTS timed out on: %s", text)


def speak(text: str) -> None:
    """Speak `text` asynchronously. Returns immediately."""
    if not text:
        return
    threading.Thread(target=_speak_blocking, args=(text,), daemon=True).start()
