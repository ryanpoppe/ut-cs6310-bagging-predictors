"""Bootstrap aggregation (bagging) for classification.

Paper context:
    Leo Breiman, "Bagging Predictors", Machine Learning, 1996.

This module mirrors the basic classification recipe from the paper:
1. Draw bootstrap replicates of the training set.
2. Train one unstable base learner per replicate.
3. Aggregate by plurality vote.

The implementation is intentionally explicit and heavily commented so the code
can double as project documentation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .tree import DecisionTreeClassifier


class BaggingClassifier:
    """A simple bagging ensemble for classification tasks.

    Parameters
    ----------
    n_estimators:
        Number of bootstrap models to fit.
    estimator_factory:
        Callable that returns a new unfitted base estimator. The default factory
        builds the custom DecisionTreeClassifier used in this project.
    random_state:
        Seed for reproducible bootstrap sampling.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        estimator_factory: Callable[[], DecisionTreeClassifier] | None = None,
        random_state: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")

        self.n_estimators = n_estimators
        self.estimator_factory = estimator_factory or DecisionTreeClassifier
        self.random_state = random_state

        self.classes_: np.ndarray | None = None
        self.estimators_: list[DecisionTreeClassifier] = []
        self.bootstrap_indices_: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingClassifier":
        """Fit one base learner on each bootstrap replicate of the training set."""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows")
        if len(X) == 0:
            raise ValueError("Cannot fit a bagging ensemble on an empty dataset")

        self.classes_ = np.unique(y)
        self.estimators_ = []
        self.bootstrap_indices_ = []

        rng = np.random.default_rng(self.random_state)
        num_samples = len(X)

        for estimator_index in range(self.n_estimators):
            # A bootstrap sample keeps the training-set size fixed but samples
            # rows with replacement, exactly matching the core bagging idea.
            bootstrap_indices = rng.integers(0, num_samples, size=num_samples)
            estimator = self.estimator_factory()
            estimator.fit(X[bootstrap_indices], y[bootstrap_indices])

            self.estimators_.append(estimator)
            self.bootstrap_indices_.append(bootstrap_indices)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict by plurality vote across the fitted base learners."""

        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        vote_counts = np.zeros((len(X), len(self.classes_)), dtype=int)

        for estimator in self.estimators_:
            predictions = estimator.predict(X)
            prediction_indices = np.array(
                [class_to_index[label] for label in predictions], dtype=int
            )
            vote_counts[np.arange(len(X)), prediction_indices] += 1

        winning_indices = np.argmax(vote_counts, axis=1)
        return self.classes_[winning_indices]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities by averaging the base learners' probabilities."""

        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        averaged_probabilities = np.zeros((len(X), len(self.classes_)), dtype=float)

        for estimator in self.estimators_:
            estimator_probabilities = estimator.predict_proba(X)

            # A bootstrap sample might accidentally miss a rare class. We align
            # each tree's probability columns back to the ensemble's class order
            # before averaging.
            aligned_probabilities = np.zeros_like(averaged_probabilities)
            for class_index, class_label in enumerate(estimator.classes_):
                ensemble_index = int(np.where(self.classes_ == class_label)[0][0])
                aligned_probabilities[:, ensemble_index] = estimator_probabilities[
                    :, class_index
                ]

            averaged_probabilities += aligned_probabilities

        averaged_probabilities /= self.n_estimators
        return averaged_probabilities

    def _check_is_fitted(self) -> None:
        """Raise a helpful error if predictions are requested too early."""

        if not self.estimators_ or self.classes_ is None:
            raise ValueError("This BaggingClassifier instance is not fitted yet")
