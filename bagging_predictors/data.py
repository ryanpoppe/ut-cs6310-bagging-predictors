"""Dataset helpers for the bagging project."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split


@dataclass(slots=True)
class DatasetBundle:
    """Container with the data and a little metadata for reporting."""

    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    target_names: list[str]


def load_dataset(name: str) -> DatasetBundle:
    """Load one of the built-in datasets chosen for this project.

    We use sklearn's built-in datasets so the project stays easy to reproduce:
    no separate download step is needed for the default experiments.
    """

    normalized_name = name.lower()
    loaders = {
        "breast_cancer": load_breast_cancer,
        "wine": load_wine,
        "iris": load_iris,
    }

    if normalized_name not in loaders:
        available = ", ".join(sorted(loaders))
        raise ValueError(f"Unknown dataset '{name}'. Available datasets: {available}")

    dataset = loaders[normalized_name]()
    return DatasetBundle(
        name=normalized_name,
        X=np.asarray(dataset.data, dtype=float),
        y=np.asarray(dataset.target),
        feature_names=list(dataset.feature_names),
        target_names=[str(name) for name in dataset.target_names],
    )


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a reproducible train/test split with class stratification."""

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
