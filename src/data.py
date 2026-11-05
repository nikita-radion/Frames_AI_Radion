"""Загрузка датасетов, разбиение train/test и подготовка признаков (общие для всех лабораторных)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEED = 42
TEST_SIZE = 0.2
FLIGHT_SAMPLE = 60_000

# ---------------------------------------------------------------- Cardiovascular Disease (классификация)
CARDIO_TARGET = "cardio"
AP_HI_RANGE = (70, 250)
AP_LO_RANGE = (40, 160)
HEIGHT_RANGE = (130, 210)
WEIGHT_RANGE = (35, 180)


def load_cardio():
    return pd.read_csv(DATA_DIR / "cardio" / "cardio_train.csv", sep=";").drop(columns="id")


def split_cardio(df=None):
    """Стратифицированное разбиение 80/20; одинаковое во всех лабораторных."""
    df = load_cardio() if df is None else df
    X = df.drop(columns=CARDIO_TARGET)
    y = df[CARDIO_TARGET].to_numpy()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def cardio_outlier_mask(X):
    """True для строк с физиологически невозможными значениями (ошибки ввода)."""
    ok = (
        X["ap_hi"].between(*AP_HI_RANGE)
        & X["ap_lo"].between(*AP_LO_RANGE)
        & (X["ap_hi"] >= X["ap_lo"])
        & X["height"].between(*HEIGHT_RANGE)
        & X["weight"].between(*WEIGHT_RANGE)
    )
    return ~ok.to_numpy()


def cardio_fix_values(X):
    """Исправляет типичные ошибки ввода без удаления строк (поэтому применимо и к test)."""
    X = X.copy()
    for col in ("ap_hi", "ap_lo"):
        v = X[col].abs().astype(float)
        for _ in range(3):
            v = v.where(v <= 300, v / 10)  # 1100 -> 110, 16020 -> 160.2
        v = v.where(v >= 20, v * 10)  # 12 -> 120
        X[col] = v
    swap = X["ap_hi"] < X["ap_lo"]
    X.loc[swap, ["ap_hi", "ap_lo"]] = X.loc[swap, ["ap_lo", "ap_hi"]].to_numpy()
    X["ap_hi"] = X["ap_hi"].clip(*AP_HI_RANGE)
    X["ap_lo"] = X["ap_lo"].clip(*AP_LO_RANGE)
    X["height"] = X["height"].clip(*HEIGHT_RANGE)
    X["weight"] = X["weight"].clip(*WEIGHT_RANGE)
    return X


def cardio_add_features(X):
    """Новые признаки на основе медицинских знаний."""
    X = X.copy()
    X["age"] = X["age"] / 365.25  # дни -> годы
    X["gender"] = (X["gender"] == 2).astype(int)  # 1 = мужчина
    X["bmi"] = X["weight"] / (X["height"] / 100) ** 2
    X["pulse_pressure"] = X["ap_hi"] - X["ap_lo"]
    X["map"] = (X["ap_hi"] + 2 * X["ap_lo"]) / 3  # среднее артериальное давление
    X["hypertension"] = ((X["ap_hi"] >= 140) | (X["ap_lo"] >= 90)).astype(int)
    return X


def prepare_cardio(X_train, y_train, X_test, clean=True, features=True):
    """Улучшенная подготовка: выбросы удаляются только из train, test исправляется (тестовая выборка не меняется)."""
    if clean:
        keep = ~cardio_outlier_mask(X_train)
        X_train, y_train = X_train[keep], y_train[keep]
        X_train, X_test = cardio_fix_values(X_train), cardio_fix_values(X_test)
    if features:
        X_train, X_test = cardio_add_features(X_train), cardio_add_features(X_test)
    return X_train, y_train, X_test


# ---------------------------------------------------------------- Flight Price (регрессия)
FLIGHT_TARGET = "price"
FLIGHT_CAT = ["airline", "source_city", "departure_time", "stops", "arrival_time", "destination_city", "class"]
FLIGHT_CAT_IMPROVED = ["airline", "source_city", "destination_city", "departure_time", "arrival_time",
                       "route", "airline_class"]
STOPS_MAP = {"zero": 0, "one": 1, "two_or_more": 2}


def load_flight(n=FLIGHT_SAMPLE):
    """Фиксированная случайная подвыборка n строк (одна и та же во всех лабораторных)."""
    df = pd.read_csv(DATA_DIR / "flight" / "Clean_Dataset.csv").drop(columns="Unnamed: 0")
    if n:
        df = df.sample(n=n, random_state=SEED).reset_index(drop=True)
    return df


def split_flight(df=None):
    df = load_flight() if df is None else df
    X = df.drop(columns=FLIGHT_TARGET)
    y = df[FLIGHT_TARGET].to_numpy(dtype=float)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


def _one_hot(X_train, X_test, cols):
    tr = pd.get_dummies(X_train, columns=cols, dtype=float)
    te = pd.get_dummies(X_test, columns=cols, dtype=float).reindex(columns=tr.columns, fill_value=0.0)
    return tr, te


def prepare_flight_baseline(X_train, X_test):
    """Бейзлайн: удаляем номер рейса (1500+ уникальных значений), one-hot для всех категориальных."""
    return _one_hot(X_train.drop(columns="flight"), X_test.drop(columns="flight"), FLIGHT_CAT)


def flight_add_features(X):
    X = X.drop(columns="flight").copy()
    unknown = set(X["stops"].unique()) - set(STOPS_MAP)
    if unknown:
        raise ValueError(f"Неизвестные значения stops: {unknown}")
    X["stops"] = X["stops"].map(STOPS_MAP)  # порядковый признак вместо one-hot
    X["is_business"] = (X["class"] == "Business").astype(int)
    X["route"] = X["source_city"] + "-" + X["destination_city"]
    X["airline_class"] = X["airline"] + "-" + X["class"]
    X["log_days_left"] = np.log(X["days_left"])
    X["last_minute"] = (X["days_left"] <= 3).astype(int)
    return X.drop(columns="class")


def prepare_flight(X_train, X_test, features=True):
    if not features:
        return prepare_flight_baseline(X_train, X_test)
    return _one_hot(flight_add_features(X_train), flight_add_features(X_test), FLIGHT_CAT_IMPROVED)
