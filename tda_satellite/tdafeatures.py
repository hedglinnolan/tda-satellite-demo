"""
Common TDA summaries beyond barcodes and landscapes: Betti curves, persistence
diagram stats, persistence entropy, persistence silhouettes.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def betti_curves(
    persistence_result: dict[int, np.ndarray],
    x_grid: np.ndarray,
    include_infinite: bool = True,
) -> dict[int, np.ndarray]:
    """Betti number at each filtration value (superlevelset: birth >= t >= death = alive).

    For each dimension k, β_k(t) = number of features alive at parameter t.
    Superlevelset: a bar (birth, death) with birth > death is alive when death <= t <= birth.
    Infinite-death bars: alive for all t <= birth (or omitted if include_infinite=False).

    Returns
    -------
    dict[int, np.ndarray]
        For each dimension, 1d array of length len(x_grid) with Betti numbers.
    """
    out = {}
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        beta = np.zeros(len(x_grid), dtype=np.float64)
        if bars.size == 0:
            out[dim] = beta
            continue
        for (birth, death) in bars:
            if np.isposinf(death):
                if include_infinite:
                    # alive for all t <= birth (superlevelset: high to low)
                    beta += (x_grid <= birth).astype(np.float64)
            else:
                # alive when death <= t <= birth
                beta += ((x_grid >= death) & (x_grid <= birth)).astype(np.float64)
        out[dim] = beta
    return out


def betti_curve_vector(
    persistence_result: dict[int, np.ndarray],
    n_samples: int = 200,
    intensity_range: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Fixed-length vector from Betti curves (H0 and H1 concatenated)."""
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
    curves = betti_curves(persistence_result, x_grid)
    return np.concatenate([curves[0], curves[1]])


def persistence_entropy(
    persistence_result: dict[int, np.ndarray],
    ignore_infinite: bool = True,
) -> dict[int, float]:
    """Persistence entropy per dimension: -sum p_i log(p_i), p_i = persistence_i / total.

    Measures "spread" of persistence; higher when persistences are more uniform.
    """
    out = {}
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        if bars.size == 0:
            out[dim] = 0.0
            continue
        if ignore_infinite:
            finite = np.isfinite(bars[:, 1])
            bars = bars[finite]
        if bars.size == 0:
            out[dim] = 0.0
            continue
        pers = bars[:, 0] - bars[:, 1]
        total = np.sum(pers)
        if total <= 0:
            out[dim] = 0.0
            continue
        p = pers / total
        p = p[p > 0]
        out[dim] = float(-np.sum(p * np.log(p)))
    return out


def persistence_silhouette(
    bars: np.ndarray,
    x_grid: np.ndarray,
    power: float = 1.0,
) -> np.ndarray:
    """Weighted persistence landscape (single curve): sum over bars of (persistence^p)*triangle.

    power=1 is the standard silhouette; power>1 emphasizes long bars.
    """
    finite = np.isfinite(bars[:, 1])
    bars = bars[finite]
    if bars.size == 0:
        return np.zeros(len(x_grid))
    pers = bars[:, 0] - bars[:, 1]
    weights = pers ** power
    total_weight = np.sum(weights)
    if total_weight <= 0:
        return np.zeros(len(x_grid))
    from .landscapes import _bar_to_triangle
    silhouette = np.zeros(len(x_grid))
    for (birth, death), w in zip(bars, weights):
        silhouette += (w / total_weight) * _bar_to_triangle(float(birth), float(death), x_grid)
    return silhouette


def persistence_silhouette_vector(
    persistence_result: dict[int, np.ndarray],
    n_samples: int = 200,
    power: float = 1.0,
    intensity_range: Optional[tuple[float, float]] = None,
) -> np.ndarray:
    """Fixed-length vector from silhouettes (H0 and H1 concatenated)."""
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
    vecs = []
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        vecs.append(persistence_silhouette(bars, x_grid, power=power))
    return np.concatenate(vecs)
