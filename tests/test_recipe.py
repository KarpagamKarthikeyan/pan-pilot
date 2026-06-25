"""Tests for the Recipe loader + RecipeRunner state machine.

These tests do not require Ollama, a webcam, or the macOS `say` binary.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from pan_pilot.recipe import Recipe, RecipeRunner, Status

REPO_ROOT = Path(__file__).resolve().parent.parent
FRIED_EGG = REPO_ROOT / "recipes" / "fried_egg.yaml"


def _make_runner(min_confidence: float = 0.6) -> RecipeRunner:
    return RecipeRunner(Recipe.from_yaml(FRIED_EGG), min_confidence_to_advance=min_confidence)


def test_recipe_loads_with_expected_shape() -> None:
    recipe = Recipe.from_yaml(FRIED_EGG)
    assert recipe.name == "Fried egg, over-easy"
    assert len(recipe.steps) == 5
    assert recipe.steps[0].id == "heat_oil"
    assert "oil_hot" in recipe.steps[0].expected_states


def test_all_states_aggregates_step_states_and_includes_unknown() -> None:
    recipe = Recipe.from_yaml(FRIED_EGG)
    states = recipe.all_states
    assert "oil_hot" in states
    assert "egg_flipped" in states
    assert "unknown" in states
    assert states.count("oil_hot") == 1


def test_start_returns_first_step_entry_cue_and_running_status() -> None:
    runner = _make_runner()
    cue = runner.start()
    assert runner.state.status is Status.RUNNING
    assert runner.state.step_index == 0
    assert cue is not None
    assert "medium heat" in cue.lower()


def test_advances_on_matching_state_with_sufficient_confidence() -> None:
    runner = _make_runner(min_confidence=0.6)
    runner.start()
    cue = runner.tick("oil_hot", 0.9, "oil shimmers in the pan")
    assert runner.state.step_index == 1
    assert cue is not None
    assert "egg" in cue.lower()


def test_does_not_advance_below_confidence_threshold() -> None:
    runner = _make_runner(min_confidence=0.6)
    runner.start()
    cue = runner.tick("oil_hot", 0.2, "maybe oil, hard to tell")
    assert cue is None
    assert runner.state.step_index == 0


def test_does_not_advance_on_unrelated_state() -> None:
    runner = _make_runner(min_confidence=0.5)
    runner.start()
    cue = runner.tick("egg_flipped", 0.95, "an already-flipped egg, somehow")
    assert cue is None
    assert runner.state.step_index == 0


def test_advances_on_timeout_with_timeout_cue() -> None:
    runner = _make_runner()
    runner.start()
    # Force the entered-at timestamp into the past beyond max_duration.
    runner.state.step_entered_at = time.time() - 999
    cue = runner.tick("unknown", 0.0, "no signal")
    assert runner.state.step_index == 1
    assert cue is not None
    # The timeout cue mentions oil because step 0 is heat_oil.
    assert cue.lower() != ""


def test_run_to_completion_drives_status_to_done() -> None:
    runner = _make_runner(min_confidence=0.5)
    runner.start()
    transitions = [
        ("oil_hot", 0.9),
        ("whites_setting", 0.9),
        ("whites_set", 0.9),
        ("egg_flipped", 0.9),
        ("plated", 0.9),
    ]
    for state, conf in transitions:
        runner.tick(state, conf, "ok")
    assert runner.state.status is Status.DONE
    assert runner.state.step_index >= len(runner.recipe.steps)


def test_stop_resets_to_idle() -> None:
    runner = _make_runner()
    runner.start()
    runner.stop()
    assert runner.state.status is Status.IDLE
    assert runner.state.step_index == -1
