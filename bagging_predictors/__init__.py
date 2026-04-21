"""Bagging predictors project package.

This package contains a teaching-oriented implementation of a simple
classification tree and a bagging ensemble built on top of it.
"""

from .bagging import BaggingClassifier
from .tree import DecisionTreeClassifier

__all__ = ["BaggingClassifier", "DecisionTreeClassifier"]
