"""
Dimensionality reduction (PCA) and SVM classification on landscape embeddings (paper Section 4b).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split


def fit_pca(embeddings: np.ndarray, n_components: int = 3) -> PCA:
    """Fit PCA on landscape vectors (unsupervised)."""
    pca = PCA(n_components=n_components)
    pca.fit(embeddings)
    return pca


def fit_svm(X_train: np.ndarray, y_train: np.ndarray, **svm_kwargs) -> SVC:
    """Fit linear SVM for binary classification (paper: SVM on 3D PCA projection)."""
    kwargs = {"kernel": "linear", "C": 1.0}
    kwargs.update(svm_kwargs)
    clf = SVC(**kwargs)
    clf.fit(X_train, y_train)
    return clf


def train_tda_svm_pipeline(
    embeddings: np.ndarray,
    labels: np.ndarray,
    n_pca_components: int = 3,
    test_size: float = 0.36,
    random_state: Optional[int] = None,
):
    """Train PCA + SVM pipeline. Returns pca, svm, X_train, X_test, y_train, y_test, X_proj."""
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    pca = fit_pca(X_train, n_components=n_pca_components)
    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)
    svm = fit_svm(X_train_pca, y_train)
    return {
        "pca": pca,
        "svm": svm,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_pca": X_train_pca,
        "X_test_pca": X_test_pca,
        "embeddings": embeddings,
        "X_proj": pca.transform(embeddings),
    }
