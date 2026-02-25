"""
Load MODIS-style cloud imagery from the sugar-flower-fish-or-gravel dataset.

Repository: https://github.com/raspstephan/sugar-flower-fish-or-gravel
Example images (Sugar, Flower, Fish, Gravel) are used as stand-ins for the paper's
mesoscale cloud organization classes; the same TDA pipeline applies.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Optional, Union

import numpy as np

# Raw GitHub URLs for the four example class images (paper-style cloud patterns)
SUGAR_FLOWER_FISH_GRAVEL_BASE = (
    "https://raw.githubusercontent.com/raspstephan/sugar-flower-fish-or-gravel/master/example_images"
)
EXAMPLE_IMAGES = [
    ("Sugar.jpeg", 0),
    ("Flower.jpeg", 1),
    ("Fish.jpeg", 2),
    ("Gravel.jpeg", 3),
]
CLASS_NAMES = ["Sugar", "Flower", "Fish", "Gravel"]


def download_sugar_flower_examples(target_dir: Union[str, Path]) -> list[Path]:
    """Download the four example class images (Sugar, Flower, Fish, Gravel) into target_dir."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, _ in EXAMPLE_IMAGES:
        url = f"{SUGAR_FLOWER_FISH_GRAVEL_BASE}/{filename}"
        path = target_dir / filename
        if not path.is_file():
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


def _load_image(path: Path) -> np.ndarray:
    """Load image as float64 array; convert to grayscale if RGB."""
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("PIL/Pillow is required to load MODIS example images. Install with: pip install Pillow")
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 3:
        # ITU-R BT.601-7 luma (same as preprocessing.rgb_to_grayscale)
        arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float64)
    else:
        arr = np.asarray(arr, dtype=np.float64)
    return arr


def load_sugar_flower_examples(
    data_dir: Union[str, Path],
    patch_size: tuple[int, int] = (96, 96),
    patches_per_image: int = 25,
    rng: Optional[np.random.Generator] = None,
) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """Load example MODIS-style images and extract fixed-size patches for TDA.

    For each of the four class images (Sugar, Flower, Fish, Gravel), loads the image,
    converts to grayscale, and extracts `patches_per_image` random patches of `patch_size`.
    If an image is smaller than patch_size, it is resized to patch_size and used as one patch.

    Returns:
        images: List of grayscale patches (each shape patch_size, float64).
        labels: Array of integer labels 0..3 (Sugar, Flower, Fish, Gravel).
        class_names: List of class name strings.
    """
    rng = rng or np.random.default_rng(42)
    data_dir = Path(data_dir)
    ph, pw = patch_size

    images: list[np.ndarray] = []
    labels: list[int] = []

    for filename, label in EXAMPLE_IMAGES:
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Example image not found: {path}. Run download_sugar_flower_examples('{data_dir}') first."
            )
        im = _load_image(path)
        h, w = im.shape[:2]

        if h < ph or w < pw:
            # Resize to patch_size and use as single patch (repeat to get patches_per_image)
            from PIL import Image
            im_u8 = np.clip(im, 0, 255).astype(np.uint8)
            pil = Image.fromarray(im_u8)
            pil = pil.resize((pw, ph), getattr(Image, "Resampling", Image).BILINEAR)
            patch = np.asarray(pil, dtype=np.float64)
            for _ in range(patches_per_image):
                images.append(patch.copy())
                labels.append(label)
            continue

        for _ in range(patches_per_image):
            i = rng.integers(0, h - ph + 1)
            j = rng.integers(0, w - pw + 1)
            patch = im[i : i + ph, j : j + pw]
            images.append(np.asarray(patch, dtype=np.float64))
            labels.append(label)

    return images, np.array(labels, dtype=np.intp), CLASS_NAMES.copy()


def load_sugar_flower_examples_simple(
    data_dir: Union[str, Path],
    patch_size: tuple[int, int] = (96, 96),
) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """Load one patch per class (resize if needed). Useful for quick demos with 4 samples."""
    rng = np.random.default_rng(0)
    return load_sugar_flower_examples(
        data_dir, patch_size=patch_size, patches_per_image=1, rng=rng
    )


def load_sugar_flower_two_class(
    data_dir: Union[str, Path],
    n_per_class: int = 80,
    patch_size: tuple[int, int] = (96, 96),
    rng: Optional[np.random.Generator] = None,
) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """Load Sugar (0) and Flower (1) only, with n_per_class 96×96 patches each (160 total).

    Uses real MODIS-style imagery from the repo so the demo shows TDA on real micro-features
    and the PCA plot has natural spread instead of two collapsed blobs.
    """
    rng = rng or np.random.default_rng(42)
    all_images, all_labels, all_names = load_sugar_flower_examples(
        data_dir, patch_size=patch_size, patches_per_image=n_per_class, rng=rng
    )
    mask = (all_labels == 0) | (all_labels == 1)
    images = [all_images[i] for i in range(len(all_labels)) if mask[i]]
    labels = all_labels[mask]
    class_names = [all_names[0], all_names[1]]  # Sugar, Flower
    return images, labels, class_names
