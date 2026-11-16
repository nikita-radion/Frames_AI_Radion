"""Случайный лес и градиентный бустинг на основе BinnedTree."""
import numpy as np

from ._utils import check_binary, check_X, check_Xy, sigmoid
from .tree import BinnedTree, Binner


class _Forest:
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features="sqrt", bootstrap=True, max_bins=64, random_state=None):
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_split, self.min_samples_leaf = min_samples_split, min_samples_leaf
        self.max_features, self.bootstrap = max_features, bootstrap
        self.max_bins, self.random_state = max_bins, random_state

    def _fit(self, X, y):
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.trees_ = []
        imp = np.zeros(X.shape[1])
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n) if self.bootstrap else np.arange(n)
            tree = BinnedTree(self.max_depth, self.min_samples_split, self.min_samples_leaf, self.max_features, rng)
            tree.fit(Xb[idx], y[idx], self.binner_.n_bins_)
            imp += tree.importances_ / max(tree.importances_.sum(), 1e-12)
            self.trees_.append(tree)
        self.feature_importances_ = imp / self.n_estimators
        return self

    def _mean_prediction(self, X):
        Xb = self.binner_.transform(X)
        return np.mean([t.predict(Xb) for t in self.trees_], axis=0)


class MyRandomForestRegressor(_Forest):
    def __init__(self, n_estimators=100, max_features=1.0, **kw):
        super().__init__(n_estimators=n_estimators, max_features=max_features, **kw)

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        return self._fit(X, y.astype(np.float64))

    def predict(self, X):
        return self._mean_prediction(X)


class MyRandomForestClassifier(_Forest):
    """Вероятность = среднее долей класса 1 в листьях деревьев (как predict_proba в sklearn)."""

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        self.classes_, t = check_binary(y)
        return self._fit(X, t)

    def predict_proba(self, X):
        p = self._mean_prediction(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


