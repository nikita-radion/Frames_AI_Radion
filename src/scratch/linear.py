"""Логистическая регрессия (градиентный спуск) и линейная/гребневая регрессия (аналитическое решение)."""
import numpy as np

from ._utils import check_binary, check_X, check_Xy, sigmoid


class MyLogisticRegression:
    """Минимизирует mean(logloss) + ||w||^2 / (2*C*n) — та же целевая функция, что у sklearn (L2)."""

    def __init__(self, C=1.0, lr=0.5, n_iter=3000, tol=1e-7):
        if C <= 0:
            raise ValueError("C > 0")
        self.C, self.lr, self.n_iter, self.tol = C, lr, n_iter, tol

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        self.classes_, t = check_binary(y)
        n, d = X.shape
        lam = 1.0 / (self.C * n)
        w, b = np.zeros(d), 0.0
        self.loss_history_ = []
        prev = np.inf
        for it in range(self.n_iter):
            p = sigmoid(X @ w + b)
            err = p - t
            w -= self.lr * (X.T @ err / n + lam * w)
            b -= self.lr * err.mean()
            pc = np.clip(p, 1e-12, 1 - 1e-12)
            loss = -np.mean(t * np.log(pc) + (1 - t) * np.log(1 - pc)) + 0.5 * lam * (w @ w)
            self.loss_history_.append(loss)
            if abs(prev - loss) < self.tol:
                break
            prev = loss
        self.coef_, self.intercept_, self.n_iter_ = w, b, it + 1
        return self

    def predict_proba(self, X):
        p = sigmoid(check_X(X) @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class MyLinearRegression:
    """МНК; при alpha > 0 — гребневая регрессия (L2), свободный член не штрафуется."""

    def __init__(self, alpha=0.0):
        if alpha < 0:
            raise ValueError("alpha >= 0")
        self.alpha = alpha

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        y = y.astype(np.float64)
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean  # центрирование = нештрафуемый intercept
        if self.alpha > 0:
            w = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(X.shape[1]), Xc.T @ yc)
        else:
            w = np.linalg.lstsq(Xc, yc, rcond=None)[0]  # устойчиво к мультиколлинеарности (one-hot)
        self.coef_, self.intercept_ = w, y_mean - x_mean @ w
        return self

    def predict(self, X):
        return check_X(X) @ self.coef_ + self.intercept_
