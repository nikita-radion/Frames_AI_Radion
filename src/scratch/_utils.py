import numpy as np


def check_X(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Ожидается 2D-массив признаков, получено {X.ndim}D")
    if not np.isfinite(X).all():
        raise ValueError("X содержит NaN/inf — заполните пропуски до обучения")
    return X


def check_Xy(X, y):
    X = check_X(X)
    y = np.asarray(y).ravel()
    if len(X) != len(y):
        raise ValueError(f"Разная длина X ({len(X)}) и y ({len(y)})")
    if len(X) == 0:
        raise ValueError("Пустая обучающая выборка")
    return X, y


def check_binary(y):
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"Поддерживается только бинарная классификация, классы: {classes}")
    return classes, (y == classes[1]).astype(np.float64)


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # численно устойчиво, без переполнения exp
