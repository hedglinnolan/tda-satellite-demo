"""
Visualization of persistence barcodes, landscapes, and PCA+SVM (paper Figures 4, 6, 7, 10).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

__all__ = [
    "plot_persistence_barcode",
    "plot_persistence_landscape",
    "plot_pca_svm_3d",
    "plot_betti_curves",
    "plot_persistence_diagram",
    "plot_persistence_silhouette",
]


def plot_persistence_barcode(
    persistence_result: dict,
    ax=None,
    title: str = "Persistence barcode",
    xlabel: str = "Intensity (decreasing)",
):
    """Plot H0 (red) and H1 (blue) barcodes (paper style)."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    colors = {0: "red", 1: "blue"}
    y_pos = 0
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        for i, (birth, death) in enumerate(bars):
            if np.isposinf(death):
                death_plot = birth - 1  # extend bar for display
            else:
                death_plot = death
            ax.barh(y_pos, birth - death_plot, left=death_plot, height=0.6, color=colors[dim])
            y_pos += 1
    ax.set_ylabel("Feature index")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.invert_xaxis()
    return ax


def plot_persistence_landscape(
    persistence_result: dict,
    n_functions: int = 5,
    n_points: int = 200,
    ax=None,
    title: str = "Persistence landscape",
):
    """Plot first n_functions landscape curves for H0 and H1 (paper Figure 6/7)."""
    from .landscapes import persistence_landscape_from_barcode

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    all_bars = []
    for bars in persistence_result.values():
        if bars.size > 0:
            finite = np.isfinite(bars[:, 1])
            all_bars.extend(bars[finite])
    if not all_bars:
        ax.set_title(title)
        return ax
    arr = np.array(all_bars)
    x_min, x_max = np.min(arr[:, 1]), np.max(arr[:, 0])
    x_grid = np.linspace(x_min, x_max, n_points)
    colors = {0: "red", 1: "blue"}
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        landscape = persistence_landscape_from_barcode(bars, x_grid, n_landscape_functions=n_functions)
        for k in range(landscape.shape[0]):
            ax.plot(x_grid, landscape[k], color=colors[dim], alpha=0.8 - 0.15 * k)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Landscape height")
    ax.set_title(title)
    return ax


def plot_pca_svm_3d(
    X_proj: np.ndarray,
    y: np.ndarray,
    svm,
    pca,
    class_names: Optional[list] = None,
    ax=None,
    point_size: float = 45,
    show_plane: bool = True,
    jitter_if_collapsed: bool = True,
    jitter_seed: int = 42,
):
    """Plot 3D PCA projection with SVM separating plane (paper Figure 10).

    Uses visible point size and optional edge color so all samples show clearly.
    When one PCA axis has near-zero variance (e.g. all points collapse to two blobs),
    adds small jitter so that 'all n points' are visibly distinct.
    """
    if ax is None:
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

    # Optional jitter so that when points collapse (e.g. perfect separability), all n show
    X_plot = np.asarray(X_proj, dtype=np.float64, copy=True)
    if jitter_if_collapsed and X_plot.size >= 6:
        rng = np.random.default_rng(jitter_seed)
        ranges = np.ptp(X_plot, axis=0)
        median_range = np.median(ranges[ranges > 0]) if np.any(ranges > 0) else 1.0
        for d in range(3):
            if ranges[d] <= 1e-6 * median_range or (median_range > 0 and ranges[d] < 1e-8):
                jitter = 0.02 * median_range
                X_plot[:, d] += rng.uniform(-jitter, jitter, size=X_plot.shape[0])

    classes = np.unique(y)
    if class_names is None:
        class_names = [str(c) for c in classes]
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(classes), 2)))
    for i, c in enumerate(classes):
        mask = y == c
        ax.scatter(
            X_plot[mask, 0],
            X_plot[mask, 1],
            X_plot[mask, 2],
            c=[colors[i]],
            label="{} (n={})".format(class_names[i] if i < len(class_names) else str(c), np.sum(mask)),
            alpha=0.75,
            s=point_size,
            edgecolors="k",
            linewidths=0.4,
        )
    if show_plane:
        coef = svm.coef_.ravel()
        b = svm.intercept_[0]
        # Extend grid with margin so plane is clearly visible across the point cloud
        margin = 0.15
        x_min, x_max = X_proj[:, 0].min(), X_proj[:, 0].max()
        y_min, y_max = X_proj[:, 1].min(), X_proj[:, 1].max()
        x_range = x_max - x_min or 1
        y_range = y_max - y_min or 1
        xx = np.linspace(x_min - margin * x_range, x_max + margin * x_range, 15)
        yy = np.linspace(y_min - margin * y_range, y_max + margin * y_range, 15)
        XX, YY = np.meshgrid(xx, yy)
        if np.abs(coef[2]) < 1e-10:
            ZZ = np.zeros_like(XX)
        else:
            ZZ = (-coef[0] * XX - coef[1] * YY - b) / coef[2]
        z_min, z_max = X_proj[:, 2].min(), X_proj[:, 2].max()
        z_range = z_max - z_min or 1
        ZZ = np.clip(ZZ, z_min - 0.5 * z_range, z_max + 0.5 * z_range)
        ax.plot_surface(XX, YY, ZZ, alpha=0.25, color="gray", edgecolor="none")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.legend(loc="upper left", fontsize=9)
    return ax


def plot_betti_curves(
    persistence_result: dict,
    n_points: int = 200,
    ax=None,
    title: str = "Betti curves",
):
    """Plot β₀(t) and β₁(t): number of features alive at each intensity t."""
    from .tdafeatures import betti_curves
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    all_bars = []
    for bars in persistence_result.values():
        if bars.size > 0:
            finite = np.isfinite(bars[:, 1])
            all_bars.extend(bars[finite])
    if not all_bars:
        ax.set_title(title)
        return ax
    arr = np.array(all_bars)
    x_min, x_max = np.min(arr[:, 1]), np.max(arr[:, 0])
    x_grid = np.linspace(x_min, x_max, n_points)
    curves = betti_curves(persistence_result, x_grid)
    colors = {0: "red", 1: "blue"}
    for dim in (0, 1):
        ax.plot(x_grid, curves[dim], color=colors[dim], label=r"$\beta_{}$ (H{})".format(dim, dim))
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Betti number")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_persistence_diagram(
    persistence_result: dict,
    ax=None,
    title: str = "Persistence diagram",
    plot_diagonal: bool = True,
    inf_value: Optional[float] = None,
):
    """Plot birth vs death (points above diagonal). Infinite death shown at inf_value."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    if inf_value is None:
        inf_value = 300
        for bars in persistence_result.values():
            if bars.size > 0 and np.any(np.isfinite(bars[:, 1])):
                inf_value = max(inf_value, np.max(bars[np.isfinite(bars[:, 1])]) + 20)
    colors = {0: "red", 1: "blue"}
    all_b, all_d = [], []
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        if bars.size == 0:
            continue
        birth = bars[:, 0]
        death = bars[:, 1]
        death_plot = np.where(np.isposinf(death), inf_value, death)
        ax.scatter(birth, death_plot, c=colors[dim], label=f"H{dim}", alpha=0.7, s=25)
        all_b.extend(birth)
        all_d.extend(death_plot)
    if plot_diagonal and all_b:
        lim_lo = min(min(all_b), min(all_d))
        lim_hi = max(max(all_b), max(all_d))
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", alpha=0.5, label="diagonal")
    ax.set_xlabel("Birth (intensity)")
    ax.set_ylabel("Death (intensity)")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal")
    return ax


def plot_persistence_silhouette(
    persistence_result: dict,
    n_points: int = 200,
    power: float = 1.0,
    ax=None,
    title: str = "Persistence silhouette",
):
    """Plot weighted average of landscape (one curve per dimension)."""
    from .tdafeatures import persistence_silhouette
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    all_bars = []
    for bars in persistence_result.values():
        if bars.size > 0:
            finite = np.isfinite(bars[:, 1])
            all_bars.extend(bars[finite])
    if not all_bars:
        ax.set_title(title)
        return ax
    arr = np.array(all_bars)
    x_min, x_max = np.min(arr[:, 1]), np.max(arr[:, 0])
    x_grid = np.linspace(x_min, x_max, n_points)
    colors = {0: "red", 1: "blue"}
    for dim in (0, 1):
        bars = persistence_result.get(dim, np.zeros((0, 2)))
        sil = persistence_silhouette(bars, x_grid, power=power)
        ax.plot(x_grid, sil, color=colors[dim], label=f"H{dim} (power={power})")
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Silhouette")
    ax.set_title(title)
    ax.legend()
    return ax
