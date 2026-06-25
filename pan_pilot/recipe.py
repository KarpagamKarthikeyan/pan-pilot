"""Recipe loader + state machine.

A recipe is a YAML file: a name, a description, and an ordered list of
steps. Each step lists the visual states that satisfy it and the voice
cues to speak when the step starts and when it advances. The state machine
walks the steps in order, advancing on either a confident visual match or
the step's max-duration timeout.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import List, Optional

import yaml


class Status(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    DONE = "done"


@dataclass(frozen=True)
class Step:
    id: str
    instruction: str
    expected_states: List[str]
    voice_cue_entry: str
    voice_cue_complete: str
    voice_cue_timeout: str
    max_duration_seconds: float


@dataclass
class Recipe:
    name: str
    description: str
    steps: List[Step]

    @property
    def all_states(self) -> List[str]:
        """Every state any step cares about, plus 'unknown' as a fallback."""
        seen: List[str] = []
        for step in self.steps:
            for state in step.expected_states:
                if state not in seen:
                    seen.append(state)
        if "unknown" not in seen:
            seen.append("unknown")
        return seen

    @classmethod
    def from_yaml(cls, path: Path) -> "Recipe":
        data = yaml.safe_load(path.read_text())
        steps = [
            Step(
                id=str(s["id"]),
                instruction=str(s["instruction"]),
                expected_states=[str(x) for x in s.get("expected_states", [])],
                voice_cue_entry=str(s.get("voice_cue_entry", "")),
                voice_cue_complete=str(s.get("voice_cue_complete", "")),
                voice_cue_timeout=str(s.get("voice_cue_timeout", "")),
                max_duration_seconds=float(s.get("max_duration_seconds", 60.0)),
            )
            for s in data["steps"]
        ]
        return cls(name=str(data["name"]), description=str(data.get("description", "")), steps=steps)


@dataclass
class SessionState:
    """The state-machine snapshot the UI and orchestrator read from."""

    status: Status = Status.IDLE
    recipe_name: str = ""
    step_index: int = -1
    step_entered_at: float = 0.0
    last_inference_state: str = ""
    last_inference_confidence: float = 0.0
    last_inference_notes: str = ""
    last_event: str = ""
    history: List[str] = field(default_factory=list)


class RecipeRunner:
    """Drives a Recipe forward based on inference results + elapsed time."""

    def __init__(self, recipe: Recipe, min_confidence_to_advance: float) -> None:
        self._recipe = recipe
        self._min_confidence = min_confidence_to_advance
        self._state = SessionState(recipe_name=recipe.name)

    @property
    def recipe(self) -> Recipe:
        return self._recipe

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def current_step(self) -> Optional[Step]:
        idx = self._state.step_index
        if idx < 0 or idx >= len(self._recipe.steps):
            return None
        return self._recipe.steps[idx]

    def start(self) -> Optional[str]:
        """Begin at step 0. Returns the voice cue to speak, if any."""
        self._state.status = Status.RUNNING
        self._state.step_index = 0
        self._state.step_entered_at = time.time()
        self._state.last_event = f"Started: {self._recipe.name}"
        self._state.history.append(self._state.last_event)
        return self._recipe.steps[0].voice_cue_entry if self._recipe.steps else None

    def stop(self) -> None:
        self._state.status = Status.IDLE
        self._state.step_index = -1
        self._state.last_event = "Stopped"
        self._state.history.append(self._state.last_event)

    def tick(self, inference_state: str, inference_confidence: float, inference_notes: str) -> Optional[str]:
        """Update on a new inference. Returns a voice cue to speak, if any."""
        if self._state.status is not Status.RUNNING:
            return None

        self._state.last_inference_state = inference_state
        self._state.last_inference_confidence = inference_confidence
        self._state.last_inference_notes = inference_notes

        step = self.current_step
        if step is None:
            return None

        elapsed = time.time() - self._state.step_entered_at

        # Advance on a confident visual match.
        if (
            inference_state in step.expected_states
            and inference_confidence >= self._min_confidence
        ):
            return self._advance(step.voice_cue_complete, reason=f"matched '{inference_state}'")

        # Advance on timeout.
        if elapsed >= step.max_duration_seconds:
            return self._advance(step.voice_cue_timeout, reason=f"timed out after {int(elapsed)}s")

        return None

    def _advance(self, cue: str, *, reason: str) -> Optional[str]:
        step = self.current_step
        assert step is not None
        self._state.last_event = f"{step.id} → done ({reason})"
        self._state.history.append(self._state.last_event)
        self._state.step_index += 1
        self._state.step_entered_at = time.time()

        next_step = self.current_step
        if next_step is None:
            self._state.status = Status.DONE
            self._state.history.append(f"Finished: {self._recipe.name}")
            return cue or None

        entry_cue = next_step.voice_cue_entry
        if cue and entry_cue:
            return f"{cue}. {entry_cue}"
        return cue or entry_cue or None
