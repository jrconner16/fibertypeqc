"""Per-fiber distribution summaries shared by the result tables and the cohort report.

Quantiles use numpy's default (linear) method, so ``median`` equals pandas' ``median`` and the
``median_*`` columns of the image and mouse summaries.
"""

from __future__ import annotations

from typing import Any

import numpy as np

QUANTILES = {"q025": 0.025, "q25": 0.25, "median": 0.5, "q75": 0.75, "q975": 0.975}
MIN_FIBERS_FOR_DENSITY = 5


def finite(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def interval_summary(values: Any) -> dict[str, float | int | None]:
    """n, median, 50% (q25–q75) and 95% (q025–q975) intervals of the finite values."""
    array = finite(values)
    row: dict[str, float | int | None] = {"n_fibers": int(array.size)}
    for name, q in QUANTILES.items():
        row[name] = float(np.quantile(array, q)) if array.size else None
    return row


def density(values: Any, low: float, high: float, points: int = 160) -> np.ndarray | None:
    """Gaussian kernel density on ``points`` grid cells from ``low`` to ``high``, peak 1.

    Binned (histogram, then kernel convolution), so it stays fast on whole-section fiber counts.
    The bandwidth is Silverman's rule. None when there are too few values or no spread.
    """
    array = finite(values)
    if array.size < MIN_FIBERS_FOR_DENSITY or high <= low:
        return None
    sd = float(np.std(array, ddof=1))
    iqr = float(np.subtract(*np.quantile(array, [0.75, 0.25])))
    spread = min(sd, iqr / 1.34)
    if not spread > 0:  # e.g. most values identical: fall back to the SD
        spread = sd
    if not spread > 0:
        return None
    bandwidth = 0.9 * spread * array.size ** (-0.2)
    counts, _ = np.histogram(array, bins=points, range=(low, high))
    step = (high - low) / points
    half = int(np.ceil(4 * bandwidth / step))
    offsets = np.arange(-half, half + 1) * step
    kernel = np.exp(-0.5 * (offsets / bandwidth) ** 2)
    smooth = np.convolve(counts.astype(float), kernel, mode="same")
    if half >= points:  # np.convolve "same" keeps the longer input's length
        start = (smooth.size - points) // 2
        smooth = smooth[start : start + points]
    peak = smooth.max()
    return smooth / peak if peak > 0 else None
