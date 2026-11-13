"""Решающее дерево (CART) с гистограммным поиском разбиений.

Признаки заранее квантуются в <= max_bins корзин (как в LightGBM / HistGradientBoosting), после чего
лучший порог по признаку находится за один проход bincount + cumsum.

Критерий — уменьшение суммы квадратов отклонений (SSE). Для бинарного y in {0,1} оно ровно в 2 раза
меньше уменьшения взвешенного индекса Джини (n*Gini = 2*SSE), т.е. разбиения совпадают с критерием Джини.
"""
import numpy as np

from ._utils import check_binary, check_X, check_Xy


class Binner:
    def __init__(self, max_bins=64):
        if max_bins < 2:
            raise ValueError("max_bins >= 2")
        self.max_bins = max_bins

    def fit(self, X):
        X = check_X(X)
        self.edges_ = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            if len(u) <= self.max_bins:
                e = (u[:-1] + u[1:]) / 2
            else:
                e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.max_bins + 1)[1:-1]))
            self.edges_.append(e)
        self.n_bins_ = max(len(e) for e in self.edges_) + 1
        return self

    def transform(self, X):
        X = check_X(X)
        if X.shape[1] != len(self.edges_):
            raise ValueError("Число признаков отличается от train")
        dtype = np.uint8 if self.n_bins_ <= 256 else np.int32  # компактно: быстрее индексирование в узлах
        out = np.empty(X.shape, dtype=dtype)
        for j, e in enumerate(self.edges_):
            out[:, j] = np.searchsorted(e, X[:, j], side="left")  # корзина b <=> x <= edges[b]
        return out


def resolve_max_features(max_features, d):
    if max_features is None:
        return d
    if max_features == "sqrt":
        return max(1, int(np.sqrt(d)))
    if max_features == "log2":
        return max(1, int(np.log2(d)))
    if isinstance(max_features, float):
        if not 0 < max_features <= 1:
            raise ValueError("float max_features в (0, 1]")
        return max(1, int(max_features * d))
    return max(1, min(int(max_features), d))


class BinnedTree:
    """Дерево на уже квантованных данных; используется одиночным деревом, лесом и бустингом."""

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None, rng=None):
        self.max_depth, self.min_samples_split = max_depth, min_samples_split
        self.min_samples_leaf, self.max_features = min_samples_leaf, max_features
        self.rng = rng if rng is not None else np.random.default_rng()

    def fit(self, Xb, y, n_bins):
        n, d = Xb.shape
        k = resolve_max_features(self.max_features, d)
        feat, thr, left, right, value = [], [], [], [], []
        self.importances_ = np.zeros(d)
        self.depth_ = 0

        def new_node(idx):
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            value.append(y[idx].mean())
            return len(value) - 1

        root_idx = np.arange(n)
        stack = [(new_node(root_idx), root_idx, 0)]
        min_split = max(self.min_samples_split, 2 * self.min_samples_leaf)
        while stack:
            node, idx, depth = stack.pop()
            self.depth_ = max(self.depth_, depth)
            if (self.max_depth is not None and depth >= self.max_depth) or len(idx) < min_split:
                continue
            yn = y[idx]
            if np.ptp(yn) == 0:  # чистый узел
                continue
            best = self._best_split(Xb, idx, yn, n_bins, k, d)
            if best is None:
                continue
            f, b, gain = best
            self.importances_[f] += gain
            mask = Xb[idx, f] <= b
            li, ri = idx[mask], idx[~mask]
            l, r = new_node(li), new_node(ri)
            feat[node], thr[node], left[node], right[node] = f, b, l, r
            stack.append((l, li, depth + 1))
            stack.append((r, ri, depth + 1))

        self.feature_ = np.array(feat, dtype=np.int64)
        self.threshold_ = np.array(thr, dtype=np.int64)
        self.left_ = np.array(left, dtype=np.int64)
        self.right_ = np.array(right, dtype=np.int64)
        self.value_ = np.array(value, dtype=np.float64)
        self.n_leaves_ = int((self.feature_ < 0).sum())
        return self

    def _best_split(self, Xb, idx, yn, n_bins, k, d):
        """Гистограммы всех выбранных признаков считаются одним bincount (коды корзин смещены на f*n_bins)."""
        n, total = len(yn), yn.sum()
        base = total * total / n
        feats = np.sort(self.rng.choice(d, k, replace=False)) if k < d else np.arange(d)
        sub = Xb[idx] if k == d else Xb[np.ix_(idx, feats)]
        codes = (sub.astype(np.int64) + np.arange(k, dtype=np.int64) * n_bins).ravel()
        weights = np.broadcast_to(yn[:, None], sub.shape).ravel()
        cl = np.cumsum(np.bincount(codes, minlength=k * n_bins).reshape(k, n_bins), axis=1)[:, :-1]
        sl = np.cumsum(np.bincount(codes, weights=weights, minlength=k * n_bins).reshape(k, n_bins), axis=1)[:, :-1]
        cr, sr = n - cl, total - sl
        msl = self.min_samples_leaf
        valid = (cl >= msl) & (cr >= msl)
        if not valid.any():
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.where(valid, sl * sl / cl + sr * sr / cr - base, -np.inf)
        fi, b = np.unravel_index(int(np.argmax(gain)), gain.shape)
        if not gain[fi, b] > 0:
            return None
        return int(feats[fi]), int(b), float(gain[fi, b])

    def apply(self, Xb):
        """Номер листа для каждого объекта."""
        node = np.zeros(len(Xb), dtype=np.int64)
        active = np.flatnonzero(self.feature_[node] >= 0)
        while active.size:
            cur = node[active]
            go_left = Xb[active, self.feature_[cur]] <= self.threshold_[cur]
            node[active] = np.where(go_left, self.left_[cur], self.right_[cur])
            active = active[self.feature_[node[active]] >= 0]
        return node

    def predict(self, Xb):
        return self.value_[self.apply(Xb)]


class MyDecisionTreeRegressor:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None,
                 max_bins=64, random_state=None):
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf
        self.max_features, self.max_bins, self.random_state = max_features, max_bins, random_state

    def _fit(self, X, y):
        self.binner_ = Binner(self.max_bins).fit(X)
        self.tree_ = BinnedTree(self.max_depth, self.min_samples_split, self.min_samples_leaf, self.max_features,
                                np.random.default_rng(self.random_state))
        self.tree_.fit(self.binner_.transform(X), y, self.binner_.n_bins_)
        imp = self.tree_.importances_
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        return self._fit(X, y.astype(np.float64))

    def predict(self, X):
        return self.tree_.predict(self.binner_.transform(X))


class MyDecisionTreeClassifier(MyDecisionTreeRegressor):
    """Бинарная классификация; лист хранит долю класса 1 (= вероятность)."""

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        self.classes_, t = check_binary(y)
        return self._fit(X, t)

    def predict_proba(self, X):
        p = super().predict(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
