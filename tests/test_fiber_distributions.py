from __future__ import annotations

import numpy as np
import pandas as pd

from fibertypeqc.cohort_report import _half_eye_chart
from fibertypeqc.fiber_distributions import density, interval_summary


def test_interval_summary_matches_pandas_and_ignores_missing_values():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, 10.0])
    stats = interval_summary(values)
    assert stats["n_fibers"] == 5
    assert stats["median"] == values.median()
    assert stats["q25"] == values.quantile(0.25) and stats["q975"] == values.quantile(0.975)
    assert interval_summary([])["median"] is None


def test_density_is_scaled_to_a_peak_of_one_and_needs_spread():
    rng = np.random.default_rng(0)
    curve = density(rng.normal(40, 8, 2000), 0, 80)
    assert curve is not None and curve.shape == (160,) and curve.max() == 1.0
    assert 70 < int(np.argmax(curve)) < 90  # peak near 40 of 0-80
    assert density([5.0, 6.0], 0, 10) is None  # too few fibers for a density
    assert density([5.0] * 50, 0, 10) is None  # no spread


def test_half_eye_chart_draws_intervals_without_a_density():
    chart = _half_eye_chart([("m1", pd.Series([3.0, 4.0]), "var(--ink-2)")], 0, 10, "area")
    assert "<polygon" not in chart and "<circle" in chart and "n=2" in chart
    assert _half_eye_chart([("m1", pd.Series([], dtype=float), "x")], 0, 10, "area") == ""
