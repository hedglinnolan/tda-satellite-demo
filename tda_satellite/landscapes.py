"""
Persistence landscapes: vectorization of persistence barcodes for ML.

Following the paper (and Bubenik 2015): from each bar (birth, death) we form an
isosceles right triangle with hypotenuse on the x-axis (intensity), then take the
top n piecewise-linear "silhouette" functions and sample them at fixed points.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def _bar_to_triangle(birth: float, death: float, x_grid: np.ndarray) -> np.ndarray:
    """Height of the isosceles right triangle above bar (birth, death) at each x.

    Triangle: peak at midpoint ( (birth+death)/2 ), height = persistence/2 = (birth-death)/2,
    zero outside [death, birth] (since birth > death in superlevelset).
    """
    if np.isinf(death):
        return np.zeros_like(x_grid)
    mid = (birth + death) / 2.0
    half_width = (birth - death) / 2.0  # persistence / 2
    height = half_width  # so peak height = persistence/2
    # Linear slopes: from death to mid go up, from mid to birth go down
    y = np.zeros_like(x_grid, dtype=np.float64)
    left = (x_grid >= death) & (x_grid < mid)
    right = (x_grid >= mid) & (x_grid <= birth)
    y[left] = (x_grid[left] - death) / half_width * height if half_width > 0 else 0
    y[right] = (birth - x_grid[right]) / half_width * height if half_width > 0 else 0
    return y


def _barcode_to_mountain_range(bars: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    """Stack of triangle heights at each x: shape (n_bars, n_points)."""
    if bars.size == 0:
        return np.zeros((0, len(x_grid)))
    mountains = np.array(
        [_bar_to_triangle(float(b), float(d), x_grid) for b, d in bars]
    )
    return mountains


def _mountain_range_to_landscape_functions(
    mountains: np.ndarray, n_functions: int
) -> np.ndarray:
    """From (n_bars, n_points) mountain heights, compute top n_functions piecewise-linear landscapes.

    First landscape = max over bars at each x.
    Second = max over (heights minus first) at each x, etc.
    """
    n_points = mountains.shape[1]
    out = np.zeros((n_functions, n_points))
    remaining = mountains.copy()

    for k in range(n_functions):
        top = np.max(remaining, axis=0)
        out[k] = top
        # Subtract this profile from each bar (cap at 0), then take max again for next
        for i in range(remaining.shape[0]):
            remaining[i] = np.maximum(remaining[i] - top, 0.0)

    return out


def persistence_landscape_from_barcode(
    bars: np.ndarray,
    x_grid: np.ndarray,
    n_landscape_functions: int = 5,
) -> np.ndarray:
    """Compute persistence landscape functions for one dimension (H0 or H1).

    Parameters
    ----------
    bars : np.ndarray, shape (n, 2)
        (birth, death) in intensity; ignore infinite-death bars for landscape.
    x_grid : np.ndarray, 1d
        Intensity values at which to evaluate the landscape.
    n_landscape_functions : int
        Number of top landscape functions (paper uses 5).

    Returns
    -------
    np.ndarray, shape (n_landscape_functions, len(x_grid))
    """
    # Drop infinite-persistence bars (death = inf)
    finite = np.isfinite(bars[:, 1])
    bars_finite = bars[finite]
    if bars_finite.size == 0:
        return np.zeros((n_landscape_functions, len(x_grid)))

    mountains = _barcode_to_mountain_range(bars_finite, x_grid)
    return _mountain_range_to_landscape_functions(mountains, n_landscape_functions)


def persistence_landscape_vector(
    persistence_result: dict[int, np.ndarray],
    n_landscape_functions: int = 5,
    n_samples: int = 200,
    intensity_range: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Vectorize persistence into a fixed-length vector via landscapes (paper's pipeline).

    For each homology dimension (0 and 1), compute n_landscape_functions landscape
    functions sampled at n_samples points, then concatenate.

    Parameters
    ----------
    persistence_result : dict[int, np.ndarray]
        Output of compute_superlevelset_persistence (bars per dimension).
    n_landscape_functions : int
        Number of landscape functions per dimension (paper: 5).
    n_samples : int
        Number of points to sample each landscape (paper: 200).
    intensity_range : (min, max) or None
        If None, inferred from all birth/death values in persistence_result.

    Returns
    -------
    np.ndarray, shape (2 * n_landscape_functions * n_samples,) = (2000,) with defaults.
    """
    # Infer global intensity range from finite birth/death
    if intensity_range is None:
        low, high = np.inf, -np.inf
        for bars in persistence_result.values():
            if bars.size > 0:
                finite = np.isfinite(bars[:, 1])
                if np.any(finite):
                    low = min(low, np.min(bars[finite, 1]))
                    high = max(high, np.max(bars[finite, 0]))
        if low == np.inf:
            low, high = 0.0, 255.0
        intensity_range = (low, high)

    x_grid = np.linspace(intensity_range[0], intensity_range[1], n_samples)

    vectors = []
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        landscape = persistence_landscape_from_barcode(
            bars, x_grid, n_landscape_functions=n_landscape_functions
        )
        vectors.append(landscape.ravel())

    return np.concatenate(vectors)
