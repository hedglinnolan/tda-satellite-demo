"""
Superlevelset persistent homology for 2D grayscale images.

The paper uses superlevelset persistence: at each cutoff value we include pixels
with intensity *greater than* the cutoff; as the cutoff sweeps from max to min,
we track when connected components (H0) and 1D holes (H1) appear and disappear.

GUDHI's CubicalComplex uses a *sublevelset* filtration (cells appear when
filtration value is <= threshold). So we pass filtration = (max - image) so that
high-intensity pixels have low filtration and appear first, yielding superlevelset
behavior. We then convert birth/death back to intensity coordinates.
"""
from __future__ import annotations

import numpy as np

try:
    import gudhi
except ImportError:
    gudhi = None


def _to_superlevelset_filtration(image: np.ndarray) -> np.ndarray:
    """Convert intensity image to filtration values for superlevelset persistence.

    Superlevelset: include pixel when intensity >= cutoff (sweep cutoff high -> low).
    GUDHI adds cells in order of increasing filtration, so we use (max - image)
    so that high intensity = low filtration = appears first.
    """
    img = np.asarray(image, dtype=np.float64)
    return np.max(img) - img


def _filtration_to_intensity(birth: float, death: float, im_max: float) -> tuple[float, float]:
    """Convert (birth, death) in filtration space to (birth, death) in intensity.

    Filtration f = im_max - intensity, so intensity = im_max - f.
    In superlevelset, a feature is born at high intensity (low f) and dies at lower intensity (high f).
    So intensity_birth = im_max - f_birth, intensity_death = im_max - f_death,
    with intensity_birth > intensity_death.
    """
    intensity_birth = im_max - birth
    intensity_death = im_max - death
    return (intensity_birth, intensity_death)


def compute_superlevelset_persistence(
    image: np.ndarray,
    homology_dimensions: tuple[int, ...] = (0, 1),
    min_persistence: float = 0.0,
) -> dict[int, np.ndarray]:
    """Compute superlevelset persistent homology for a 2D grayscale image.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Grayscale image (any range; will be used as intensity).
    homology_dimensions : tuple of int
        Dimensions to compute (0 = components, 1 = holes). Default (0, 1).
    min_persistence : float
        Minimum persistence (in intensity units) to keep. Use 0 to keep all.

    Returns
    -------
    dict[int, np.ndarray]
        For each dimension d, an array of shape (n_features, 2) with columns
        (birth_intensity, death_intensity). Birth > death (superlevelset).
        Infinite-persistence features have death = np.inf (only in H0).
    """
    if gudhi is None:
        raise ImportError("Please install gudhi: pip install gudhi")

    img = np.asarray(image, dtype=np.float64)
    im_max = float(np.max(img))
    filtration = _to_superlevelset_filtration(img)

    # GUDHI expects 2D array for cubical complex (top-dimensional cells)
    cc = gudhi.CubicalComplex(top_dimensional_cells=filtration)
    cc.compute_persistence(homology_coeff_field=11, min_persistence=-1.0)

    result: dict[int, np.ndarray] = {}

    for dim in homology_dimensions:
        intervals = cc.persistence_intervals_in_dimension(dim)
        if intervals.size == 0:
            result[dim] = np.zeros((0, 2))
            continue

        # intervals are (birth, death) in filtration space; death may be np.inf for H0
        birth_f = intervals[:, 0]
        death_f = intervals[:, 1]
        birth_int = im_max - birth_f
        death_int = np.where(np.isposinf(death_f), np.inf, im_max - death_f)

        # For finite bars: in superlevelset, birth (intensity) > death (intensity)
        # Persistence in intensity = birth - death (when finite)
        pairs = np.column_stack([birth_int, death_int])

        if min_persistence > 0:
            finite = np.isfinite(pairs[:, 1])
            pers = np.where(finite, pairs[:, 0] - pairs[:, 1], np.inf)
            keep = finite & (pers >= min_persistence) | ~finite
            pairs = pairs[keep]

        result[dim] = pairs

    return result
