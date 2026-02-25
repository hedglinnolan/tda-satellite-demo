"""
End-to-end pipeline: image(s) -> persistence -> landscape vector(s).

Matches paper Section 4a: optional subsampling, then average of landscape vectors
per annotation.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .persistence import compute_superlevelset_persistence
from .landscapes import persistence_landscape_vector
from .preprocessing import rgb_to_grayscale, random_subsamples


def image_to_landscape_vector(
    image: np.ndarray,
    n_landscape_functions: int = 5,
    n_landscape_samples: int = 200,
    intensity_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Single grayscale image -> one persistence landscape vector."""
    if image.ndim > 2:
        image = rgb_to_grayscale(image)
    image = np.asarray(image, dtype=np.float64)
    pers = compute_superlevelset_persistence(image, homology_dimensions=(0, 1))
    return persistence_landscape_vector(
        pers,
        n_landscape_functions=n_landscape_functions,
        n_samples=n_landscape_samples,
        intensity_range=intensity_range,
    )


def annotations_to_embeddings(
    images: list[np.ndarray],
    patch_size: tuple[int, int] = (96, 96),
    n_subsamples: int = 6,
    n_landscape_functions: int = 5,
    n_landscape_samples: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Convert a list of (possibly variable-size) images to one embedding per image.

    For each image, take n_subsamples random patches of patch_size, compute
    persistence landscape vector for each, then average to get one vector per image
    (paper Section 4a).
    """
    rng = rng or np.random.default_rng()
    embeddings = []
    for im in images:
        im = np.asarray(im)
        if im.ndim > 2:
            im = rgb_to_grayscale(im)
        patches = random_subsamples(im, patch_size, n_subsamples, rng=rng)
        vectors = [
            image_to_landscape_vector(
                p,
                n_landscape_functions=n_landscape_functions,
                n_landscape_samples=n_landscape_samples,
            )
            for p in patches
        ]
        embeddings.append(np.mean(vectors, axis=0))
    return np.array(embeddings)
