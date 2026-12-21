"""Classifier factory with sparse/dense compatibility checks."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

ClassifierName = Literal["logreg", "linearsvc", "mnb", "cnb", "mlp"]


def is_nonnegative_sparse(X) -> bool:
    if sparse.issparse(X):
        if X.nnz == 0:
            return True
        return bool(X.data.min() >= -1e-12)
    arr = np.asarray(X)
    return bool(np.nanmin(arr) >= -1e-12)


def create_classifier(
    name: str,
    *,
    class_weight: str | None = None,
    C: float = 1.0,
    max_iter: int = 2000,
    random_state: int = 42,
    n_jobs: int = 1,
) -> Any:
    cw = None if class_weight in (None, "null", "None") else class_weight
    if name == "logreg":
        return LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight=cw,
            solver="saga",
            n_jobs=n_jobs,
            random_state=random_state,
        )
    if name == "linearsvc":
        return LinearSVC(
            C=C,
            max_iter=max_iter,
            class_weight=cw,
            dual="auto",
            random_state=random_state,
        )
    if name == "mnb":
        return MultinomialNB(alpha=1.0)
    if name == "cnb":
        return ComplementNB(alpha=1.0)
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
        )
    raise ValueError(f"Unknown classifier: {name}")


def compatible(name: str, X) -> tuple[bool, str]:
    """Check model/feature compatibility. NB requires non-negative features."""
    if name in {"mnb", "cnb"}:
        if not is_nonnegative_sparse(X):
            return False, "Naive Bayes требует неотрицательные признаки"
        return True, "ok"
    return True, "ok"
