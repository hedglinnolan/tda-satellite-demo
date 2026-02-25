"""
TDA for Satellite Imagery — Implementation of the pipeline from
'A Primer on Topological Data Analysis to Support Image Analysis Tasks in Environmental Science'
(Ver Hoef, Adams, King, Ebert-Uphoff).
"""

from .persistence import compute_superlevelset_persistence
from .landscapes import persistence_landscape_vector
from .preprocessing import rgb_to_grayscale, random_subsamples
from .pipeline import image_to_landscape_vector, annotations_to_embeddings
from .tdafeatures import betti_curves, betti_curve_vector, persistence_entropy, persistence_silhouette, persistence_silhouette_vector

__all__ = [
    "compute_superlevelset_persistence",
    "persistence_landscape_vector",
    "rgb_to_grayscale",
    "random_subsamples",
    "image_to_landscape_vector",
    "annotations_to_embeddings",
    "betti_curves",
    "betti_curve_vector",
    "persistence_entropy",
    "persistence_silhouette",
    "persistence_silhouette_vector",
]
