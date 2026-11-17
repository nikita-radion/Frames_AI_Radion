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


class _Boosting:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1, subsample=1.0,
                 max_bins=64, random_state=None):
        if not 0 < subsample <= 1:
            raise ValueError("subsample в (0, 1]")
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.min_samples_leaf, self.subsample = min_samples_leaf, subsample
        self.max_bins, self.random_state = max_bins, random_state

    def _raw(self, X):
        Xb = self.binner_.transform(X)
        F = np.full(len(Xb), self.init_)
        for t in self.trees_:
            F += self.learning_rate * t.predict(Xb)
        return F


class MyGradientBoostingRegressor(_Boosting):
    """Квадратичная функция потерь: каждое дерево аппроксимирует остатки y - F."""

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        y = y.astype(np.float64)
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.init_ = y.mean()
        F = np.full(n, self.init_)
        self.trees_, self.train_loss_ = [], []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, int(self.subsample * n), replace=False) if self.subsample < 1 else np.arange(n)
            tree = BinnedTree(self.max_depth, 2, self.min_samples_leaf, None, rng)
            tree.fit(Xb[idx], (y - F)[idx], self.binner_.n_bins_)
            F += self.learning_rate * tree.predict(Xb)
            self.trees_.append(tree)
            self.train_loss_.append(np.mean((y - F) ** 2))
        return self

    def predict(self, X):
        return self._raw(X)


class MyGradientBoostingClassifier(_Boosting):
    """Логистическая функция потерь: дерево строится по антиградиенту y - p,
    значения листьев — шаг Ньютона sum(g) / sum(p(1-p)) (как в sklearn GradientBoostingClassifier)."""

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        self.classes_, t = check_binary(y)
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        rng = np.random.default_rng(self.random_state)
        n = len(t)
        p0 = np.clip(t.mean(), 1e-6, 1 - 1e-6)
        self.init_ = np.log(p0 / (1 - p0))
        F = np.full(n, self.init_)
        self.trees_, self.train_loss_ = [], []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, int(self.subsample * n), replace=False) if self.subsample < 1 else np.arange(n)
            p = sigmoid(F)
            g, h = t - p, p * (1 - p)
            tree = BinnedTree(self.max_depth, 2, self.min_samples_leaf, None, rng)
            tree.fit(Xb[idx], g[idx], self.binner_.n_bins_)
            leaves = tree.apply(Xb[idx])
            m = len(tree.value_)
            num = np.bincount(leaves, weights=g[idx], minlength=m)
            den = np.bincount(leaves, weights=h[idx], minlength=m)
            tree.value_ = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
            F += self.learning_rate * tree.predict(Xb)
            self.trees_.append(tree)
            pc = np.clip(sigmoid(F), 1e-12, 1 - 1e-12)
            self.train_loss_.append(-np.mean(t * np.log(pc) + (1 - t) * np.log(1 - pc)))
        return self

    def predict_proba(self, X):
        p = sigmoid(self._raw(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
