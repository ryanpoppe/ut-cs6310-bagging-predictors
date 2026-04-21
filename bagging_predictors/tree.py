"""A small teaching-oriented CART-style classification tree.

This module intentionally favors readability and comments over cleverness.
The goal is to make it easy to connect the code to the tree ideas from the
course CART slides and to use it as the unstable base learner for bagging.

Paper context:
    Leo Breiman, "Bagging Predictors", Machine Learning, 1996.
    Bagging is especially effective for unstable learners such as decision
    trees, so this module supplies the single-tree learner used by the custom
    bagging ensemble in this project.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class TreeNode:
    """One node in the learned decision tree.

    We store both the splitting rule and the class counts that ended up in the
    node. The counts are useful for teaching, debugging, and probability
    predictions at the leaves.
    """

    depth: int
    num_samples: int
    class_counts: np.ndarray
    prediction_index: int
    gini: float
    feature_index: int | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None

    @property
    def is_leaf(self) -> bool:
        """Return True when the node no longer splits."""

        return self.feature_index is None


class DecisionTreeClassifier:
    """A simple numeric-feature classification tree using Gini impurity.

    The implementation follows the usual greedy top-down tree-growing process:
    1. Look at the samples currently in a node.
    2. Search all features and candidate thresholds.
    3. Pick the split that most reduces impurity.
    4. Recurse until a stopping rule says to stop.

    This intentionally omits advanced CART features such as pruning, surrogate
    splits, and categorical split optimization so the core learning logic stays
    visible.
    """

    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
    ) -> None:
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if min_impurity_decrease < 0.0:
            raise ValueError("min_impurity_decrease must be non-negative")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease

        self.classes_: np.ndarray | None = None
        self.n_classes_: int | None = None
        self.n_features_in_: int | None = None
        self.root_: TreeNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        """Fit the tree to numeric feature data.

        We encode the class labels as integer indices because counting class
        occurrences is the core operation behind impurity calculations.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows")
        if len(X) == 0:
            raise ValueError("Cannot fit a tree on an empty dataset")

        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        y_encoded = np.array([class_to_index[label] for label in y], dtype=int)

        self.root_ = self._grow_tree(X, y_encoded, depth=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the majority class stored at the reached leaf."""

        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        predictions = [self._predict_one(row).prediction_index for row in X]
        return self.classes_[np.asarray(predictions, dtype=int)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities from the label frequencies in each leaf."""

        self._check_is_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        probabilities = np.zeros((len(X), self.n_classes_), dtype=float)
        for row_index, row in enumerate(X):
            leaf = self._predict_one(row)
            probabilities[row_index] = leaf.class_counts / leaf.num_samples
        return probabilities

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        """Recursively build one subtree.

        The node is created before we decide whether it should split. This is a
        useful pattern because even a non-splitting node still needs its class
        counts, impurity, and majority-class prediction stored as a leaf.
        """

        class_counts = np.bincount(y, minlength=self.n_classes_).astype(int)
        prediction_index = int(np.argmax(class_counts))
        current_gini = self._gini_from_counts(class_counts, len(y))

        node = TreeNode(
            depth=depth,
            num_samples=len(y),
            class_counts=class_counts,
            prediction_index=prediction_index,
            gini=current_gini,
        )

        # These stopping rules keep the recursion finite and are the main knobs
        # that control tree complexity in this first-pass implementation.
        if len(y) < self.min_samples_split:
            return node
        if np.count_nonzero(class_counts) == 1:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node

        split = self._best_split(X, y, current_gini)
        if split is None:
            return node

        feature_index, threshold, gain = split
        if gain < self.min_impurity_decrease:
            return node

        left_mask = X[:, feature_index] < threshold
        right_mask = ~left_mask

        node.feature_index = feature_index
        node.threshold = threshold
        node.left = self._grow_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._grow_tree(X[right_mask], y[right_mask], depth + 1)
        return node

    def _best_split(
        self, X: np.ndarray, y: np.ndarray, parent_gini: float
    ) -> tuple[int, float, float] | None:
        """Search all numeric features for the best threshold split.

        We sort one feature at a time and scan possible split locations from
        left to right. This lets us update class counts incrementally instead of
        recomputing them from scratch for every threshold candidate.
        """

        best_feature: int | None = None
        best_threshold: float | None = None
        best_gain = 0.0

        num_samples, num_features = X.shape

        for feature_index in range(num_features):
            order = np.argsort(X[:, feature_index], kind="mergesort")
            feature_values = X[order, feature_index]
            sorted_y = y[order]

            left_counts = np.zeros(self.n_classes_, dtype=int)
            right_counts = np.bincount(sorted_y, minlength=self.n_classes_).astype(int)

            # Move one observation at a time from the right child candidate into
            # the left child candidate. After each move we test whether the gap
            # between adjacent feature values defines a valid threshold.
            for split_index in range(1, num_samples):
                moved_class = sorted_y[split_index - 1]
                left_counts[moved_class] += 1
                right_counts[moved_class] -= 1

                left_size = split_index
                right_size = num_samples - split_index

                if (
                    left_size < self.min_samples_leaf
                    or right_size < self.min_samples_leaf
                ):
                    continue

                previous_value = feature_values[split_index - 1]
                current_value = feature_values[split_index]

                # Equal consecutive feature values cannot define a meaningful
                # split threshold because they would send identical x-values to
                # opposite sides of the split.
                if previous_value == current_value:
                    continue

                left_gini = self._gini_from_counts(left_counts, left_size)
                right_gini = self._gini_from_counts(right_counts, right_size)

                weighted_child_gini = (
                    (left_size / num_samples) * left_gini
                    + (right_size / num_samples) * right_gini
                )

                gain = parent_gini - weighted_child_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_index
                    best_threshold = float((previous_value + current_value) / 2.0)

        if best_feature is None or best_threshold is None:
            return None
        return best_feature, best_threshold, best_gain

    @staticmethod
    def _gini_from_counts(class_counts: np.ndarray, num_samples: int) -> float:
        """Compute Gini impurity from class counts.

        Gini is 1 - sum_k p_k^2. It is small when the node is pure and larger
        when the classes are mixed together.
        """

        if num_samples == 0:
            return 0.0

        probabilities = class_counts / num_samples
        return float(1.0 - np.sum(probabilities**2))

    def _predict_one(self, row: np.ndarray) -> TreeNode:
        """Follow one observation from the root to a leaf."""

        self._check_is_fitted()
        node = self.root_
        while not node.is_leaf:
            if row[node.feature_index] < node.threshold:
                node = node.left
            else:
                node = node.right
        return node

    def _check_is_fitted(self) -> None:
        """Raise a helpful error if predict is called before fit."""

        if self.root_ is None or self.classes_ is None:
            raise ValueError("This DecisionTreeClassifier instance is not fitted yet")
