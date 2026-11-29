"""Tests for the A/B analysis primitives. Run: pytest -q"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ab_test import benjamini_hochberg, cuped, required_sample_size  # noqa: E402


def test_bh_rejects_only_the_strong_signal():
    rej = benjamini_hochberg([0.001, 0.30, 0.40, 0.55, 0.70], alpha=0.05)
    assert rej == [True, False, False, False, False]


def test_bh_rejects_nothing_when_all_null():
    assert benjamini_hochberg([0.6, 0.7, 0.8, 0.9], alpha=0.05) == [False] * 4


def test_bh_rejects_all_when_all_tiny():
    assert benjamini_hochberg([1e-6, 1e-5, 1e-4], alpha=0.05) == [True, True, True]


def test_required_sample_size_decreases_with_larger_mde():
    small = required_sample_size(0.12, mde=0.01)
    large = required_sample_size(0.12, mde=0.03)
    assert large < small


def test_cuped_reduces_variance_with_correlated_covariate():
    rng = np.random.default_rng(0)
    x_c, x_t = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    y_c = 2 * x_c + rng.normal(0, 1, 5000)
    y_t = 2 * x_t + rng.normal(0.3, 1, 5000)
    out = cuped(y_c, y_t, x_c, x_t)
    assert out["variance_reduction_pct"] > 50      # strong covariate -> big reduction


def test_cuped_no_reduction_with_useless_covariate():
    rng = np.random.default_rng(1)
    y_c, y_t = rng.normal(0, 1, 4000), rng.normal(0.2, 1, 4000)
    x_c, x_t = rng.normal(0, 1, 4000), rng.normal(0, 1, 4000)  # uncorrelated
    out = cuped(y_c, y_t, x_c, x_t)
    assert out["variance_reduction_pct"] < 5
