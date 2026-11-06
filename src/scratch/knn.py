"""K ближайших соседей (евклидова метрика, полный перебор батчами)."""
import numpy as np

from ._utils import check_X, check_Xy


class _KNNBase:
    def __init__(self, n_neighbors=5, weights="uniform", batch_size=256):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights: 'uniform' или 'distance'")
        if n_neighbors < 1:
            raise ValueError("n_neighbors >= 1")
        self.n_neighbors, self.weights, self.batch_size = n_neighbors, weights, batch_size

    def _fit(self, X, y):
        if len(X) < self.n_neighbors:
            raise ValueError(f"В train {len(X)} объектов < n_neighbors={self.n_neighbors}")
        self.X_, self.y_ = X, y
        self.sq_norms_ = np.einsum("ij,ij->i", X, X)
        return self

    def kneighbors(self, X):
        X = check_X(X)
        if X.shape[1] != self.X_.shape[1]:
            raise ValueError("Число признаков отличается от train")
        k, bs = self.n_neighbors, self.batch_size
        dist = np.empty((len(X), k))
        idx = np.empty((len(X), k), dtype=np.int64)
        for s in range(0, len(X), bs):
            B = X[s:s + bs]
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab
            d2 = np.einsum("ij,ij->i", B, B)[:, None] + self.sq_norms_[None, :] - 2.0 * (B @ self.X_.T)
            np.maximum(d2, 0.0, out=d2)
            nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
            idx[s:s + bs] = nn
            dist[s:s + bs] = np.sqrt(np.take_along_axis(d2, nn, axis=1))
        return dist, idx

    def _neighbor_weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        exact = dist < 1e-12
        w = 1.0 / np.maximum(dist, 1e-12)
        rows = exact.any(axis=1)
        w[rows] = exact[rows]  # при точном совпадении голосуют только совпавшие точки (как в sklearn)
        return w


class MyKNNClassifier(_KNNBase):
    def fit(self, X, y):
        X, y = check_Xy(X, y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        return self._fit(X, y_enc)

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        labels = self.y_[idx]
        votes = np.stack([(w * (labels == c)).sum(axis=1) for c in range(len(self.classes_))], axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class MyKNNRegressor(_KNNBase):
    def fit(self, X, y):
        X, y = check_Xy(X, y)
        return self._fit(X, y.astype(np.float64))

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        return (w * self.y_[idx]).sum(axis=1) / w.sum(axis=1)
