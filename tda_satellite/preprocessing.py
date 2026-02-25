"""
Image preprocessing for TDA on satellite imagery (paper Section 2b and 4a).

- RGB to grayscale via ITU-R BT.601-7 luma: I = 0.299*R + 0.587*G + 0.114*B
- Random subsampling of patches (e.g. 6 x 96x96 per annotation) for variable-size annotations
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def rgb_to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image to grayscale using ITU-R BT.601-7 luma (paper Eq.)."""
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        return rgb
    if rgb.shape[-1] != 3:
        raise ValueError("Expected last dimension 3 for RGB.")
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float64)


def random_subsamples(
    image: np.ndarray,
    patch_size: tuple[int, int],
    n_subsamples: int,
    rng: Optional[np.random.Generator] = None,
) -> list[np.ndarray]:
    """Extract n_subsamples random contiguous patches of shape patch_size from image.

    Paper: 6 random 96x96 subsamples per annotation to normalize for annotation size.
    """
    rng = rng or np.random.default_rng()
    h, w = image.shape[:2]
    ph, pw = patch_size
    if h < ph or w < pw:
        raise ValueError(f"Image {h}x{w} smaller than patch {ph}x{pw}")

    patches = []
    for _ in range(n_subsamples):
        i = rng.integers(0, h - ph + 1)
        j = rng.integers(0, w - pw + 1)
        patch = image[i : i + ph, j : j + pw]
        if patch.ndim > 2:
            patch = rgb_to_grayscale(patch)
        patches.append(np.asarray(patch, dtype=np.float64))
    return patches
