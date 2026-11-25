"""Unit tests for the budget calibration step (bench/engines/base.py:next_adjust)."""

from bench.engines.base import next_adjust


# First miss: shift the knob by the error (footprint 13.70 at adjust 0 -> adjust -3.70).
def test_first_step():
    assert next_adjust([{"budget_adjust_gib": 0.0, "error_gib": 3.70}]) == -3.70


# Stage-0 SGLang zipf 0.8 attempts (adjust 0 -> +3.70 err, -3.70 -> -0.97 err): secant slope 1.26,
# so the next adjust lands between them (about -2.93), not at the overshooting -2.73 of a slope-1 step.
def test_secant_step():
    h = [{"budget_adjust_gib": 0.0, "error_gib": 3.70}, {"budget_adjust_gib": -3.70, "error_gib": -0.97}]
    x = next_adjust(h)
    slope = (-0.97 - 3.70) / (-3.70)
    assert abs(x - (-3.70 + 0.97 / slope)) < 1e-9 and -3.70 < x < -2.73


# Noisy attempts with a nonsensical slope are clamped (slope 0.01 -> 0.5; negative -> 0.5).
def test_slope_clamped():
    h = [{"budget_adjust_gib": 0.0, "error_gib": 1.00}, {"budget_adjust_gib": -1.0, "error_gib": 0.99}]
    assert next_adjust(h) == -1.0 - 0.99 / 0.5
    h = [{"budget_adjust_gib": 0.0, "error_gib": 1.0}, {"budget_adjust_gib": -1.0, "error_gib": 1.5}]
    assert next_adjust(h) == -1.0 - 1.5 / 0.5
