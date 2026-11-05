"""Общая логика экспериментов всех лабораторных.

Конфигурация эксперимента — словарь флагов:
    clean      — удалить выбросы из train и исправить ошибки ввода в test (только cardio);
    features   — добавить новые признаки;
    scale      — StandardScaler (обучается на train);
    log_target — обучать регрессию на log(y), прогноз возвращается через exp.
"""
import inspect
from collections import namedtuple
from functools import partial

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, ParameterGrid, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .data import SEED, prepare_cardio, prepare_flight
from .evaluation import clf_metrics, reg_metrics, timer

PRIMARY = {"classification": ("ROC-AUC", True), "regression": ("MAE", False)}  # (метрика, больше = лучше)
BASE_CONFIG = {"clean": False, "features": False, "scale": False, "log_target": False}
RunResult = namedtuple("RunResult", "metrics fit_sec model features")


def config(**kw):
    unknown = set(kw) - set(BASE_CONFIG)
    if unknown:
        raise ValueError(f"Неизвестные ключи конфигурации: {unknown}")
    return {**BASE_CONFIG, **kw}


def is_better(task, new, old):
    metric, higher = PRIMARY[task]
    return new[metric] > old[metric] if higher else new[metric] < old[metric]


def prepare(task, cfg, X_train, y_train, X_test):
    """Подготовка признаков по конфигурации; возвращает (X_train, y_train, X_test) в виде DataFrame."""
    if task == "classification":
        return prepare_cardio(X_train, y_train, X_test, clean=cfg["clean"], features=cfg["features"])
    if task == "regression":
        if cfg["clean"]:
            raise ValueError("Для flight очистка выбросов не определена")
        Xtr, Xte = prepare_flight(X_train, X_test, features=cfg["features"])
        return Xtr, y_train, Xte
    raise ValueError(f"Неизвестная задача: {task}")


def fit_evaluate(make_model, X_train, y_train, X_test, y_test, task, scale=False, log_target=False):
    """Обучает make_model() на train и возвращает (метрики на test, время обучения, модель)."""
    Xtr, Xte = np.asarray(X_train, dtype=float), np.asarray(X_test, dtype=float)
    if scale:
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    y_fit = y_train
    if log_target:
        if task != "regression":
            raise ValueError("log_target применим только к регрессии")
        if np.any(y_train <= 0):
            raise ValueError("log_target требует положительную целевую переменную")
        y_fit = np.log(y_train)
    model = make_model()
    with timer() as t:
        model.fit(Xtr, y_fit)
    if task == "classification":
        metrics = clf_metrics(y_test, model.predict_proba(Xte))
    else:
        pred = model.predict(Xte)
        metrics = reg_metrics(y_test, np.exp(pred) if log_target else pred)
    return metrics, t["sec"], model


def run_config(make_model, cfg, task, X_train, y_train, X_test, y_test):
    """Подготовка данных по конфигурации + обучение + оценка на тестовой выборке."""
    Xtr, ytr, Xte = prepare(task, cfg, X_train, y_train, X_test)
    metrics, sec, model = fit_evaluate(make_model, Xtr, ytr, Xte, y_test, task, cfg["scale"], cfg["log_target"])
    return RunResult(metrics, sec, model, list(Xtr.columns))


def make_folds(task, cfg, X, y, n_splits=5):
    """Фолды CV; подготовка (очистка, признаки, one-hot) выполняется внутри каждого фолда — без утечки."""
    splitter_cls = StratifiedKFold if task == "classification" else KFold
    splitter = splitter_cls(n_splits=n_splits, shuffle=True, random_state=SEED)
    folds = []
    for tr, va in splitter.split(X, y):
        Xtr, ytr, Xva = prepare(task, cfg, X.iloc[tr], y[tr], X.iloc[va])
        folds.append((Xtr, ytr, Xva, y[va]))
    return folds


def cv_evaluate(make_model, folds, task, cfg):
    rows = [fit_evaluate(make_model, *fold, task, cfg["scale"], cfg["log_target"])[0] for fold in folds]
    return pd.DataFrame(rows).mean().to_dict()


def check_hypotheses(make_model, hypotheses, X, y, task, base_cfg, n_splits=5):
    """Жадная проверка гипотез на CV (только train).

    hypotheses — список (название, изменение конфигурации). Каждая гипотеза добавляется к текущей лучшей
    конфигурации и принимается, если основная метрика улучшилась.
    """
    cache = {}

    def score(cfg):
        key = (cfg["clean"], cfg["features"])
        if key not in cache:
            cache[key] = make_folds(task, cfg, X, y, n_splits)
        return cv_evaluate(make_model, cache[key], task, cfg)

    current = config(**base_cfg)
    current_score = score(current)
    rows = [{"гипотеза": "бейзлайн", **current_score, "принята": "—"}]
    for name, update in hypotheses:
        candidate = config(**{**current, **update})
        s = score(candidate)
        accepted = is_better(task, s, current_score)
        rows.append({"гипотеза": name, **s, "принята": "да" if accepted else "нет"})
        if accepted:
            current, current_score = candidate, s
    return pd.DataFrame(rows).set_index("гипотеза"), current


def grid_search(make_model, param_grid, cfg, X, y, task, n_splits=3):
    """Перебор гиперпараметров по сетке на CV (только train). Возвращает (таблица, лучшие параметры)."""
    folds = make_folds(task, cfg, X, y, n_splits)
    grid = list(ParameterGrid(param_grid))
    rows = [{**p, **cv_evaluate(partial(make_model, **p), folds, task, cfg)} for p in grid]
    metric, higher = PRIMARY[task]
    scores = np.array([r[metric] for r in rows])
    best = grid[int(np.argmax(scores) if higher else np.argmin(scores))]
    table = pd.DataFrame(rows).sort_values(metric, ascending=not higher).reset_index(drop=True)
    return table, {k: (v.item() if isinstance(v, np.generic) else v) for k, v in best.items()}


def show_source(*objects):
    """Выводит исходный код собственной реализации прямо в ноутбук."""
    for obj in objects:
        print(inspect.getsource(obj))
