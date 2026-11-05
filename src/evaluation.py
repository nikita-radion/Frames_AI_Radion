"""Метрики качества и журнал результатов (сохраняется в results/<lab>.json для итогового ноутбука)."""
import json
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)

from .data import ROOT

RESULTS_DIR = ROOT / "results"
CLF_METRICS = ["ROC-AUC", "F1", "Accuracy"]
REG_METRICS = ["MAE", "RMSE", "R2"]
VARIANTS = ["sklearn baseline", "sklearn improved", "custom", "custom improved"]


def clf_metrics(y_true, proba, threshold=0.5):
    """proba — вероятность положительного класса (1)."""
    proba = np.asarray(proba)
    if proba.ndim == 2:
        proba = proba[:, 1]
    pred = (proba >= threshold).astype(int)
    return {"ROC-AUC": roc_auc_score(y_true, proba), "F1": f1_score(y_true, pred),
            "Accuracy": accuracy_score(y_true, pred)}


def reg_metrics(y_true, pred):
    return {"MAE": mean_absolute_error(y_true, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
            "R2": r2_score(y_true, pred)}


@contextmanager
def timer():
    """with timer() as t: ...;  t['sec'] — время выполнения блока."""
    t = {}
    start = time.perf_counter()
    yield t
    t["sec"] = time.perf_counter() - start


class ResultsLog:
    def __init__(self, lab, algorithm):
        self.lab, self.algorithm, self.rows = lab, algorithm, []

    def add(self, task, variant, metrics, fit_sec=None, params=None):
        """params — конфигурация/гиперпараметры варианта (сохраняются в JSON для итогового ноутбука)."""
        if task not in ("classification", "regression"):
            raise ValueError(task)
        if variant not in VARIANTS:
            raise ValueError(f"variant должен быть одним из {VARIANTS}")
        self.rows = [r for r in self.rows if not (r["task"] == task and r["variant"] == variant)]
        row = {"lab": self.lab, "algorithm": self.algorithm, "task": task, "variant": variant,
               **{k: float(v) for k, v in metrics.items()},
               "fit_sec": None if fit_sec is None else round(float(fit_sec), 3),
               "params": params or {}}
        self.rows.append(row)
        return pd.DataFrame([metrics], index=[variant]).round(4)

    def table(self, task):
        cols = CLF_METRICS if task == "classification" else REG_METRICS
        df = pd.DataFrame([r for r in self.rows if r["task"] == task])
        if df.empty:
            return df
        order = [v for v in VARIANTS if v in set(df["variant"])]
        return df.set_index("variant").loc[order, cols + ["fit_sec"]].round(4)

    def save(self):
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{self.lab}.json"
        path.write_text(json.dumps(self.rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return 'OK'


def compare(log, task, a, b):
    """Таблица двух вариантов и строка разности (b − a)."""
    t = log.table(task)
    missing = {a, b} - set(t.index)
    if missing:
        raise KeyError(f"Нет результатов для {missing}")
    t = t.loc[[a, b]].astype(float)
    t.loc[f"Δ ({b} − {a})"] = t.loc[b] - t.loc[a]
    return t.round(4)


def load_all_results():
    rows = []
    for path in sorted(RESULTS_DIR.glob("lab*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise FileNotFoundError(f"Нет результатов в {RESULTS_DIR}: сначала выполните ноутбуки lab1-lab5")
    return pd.DataFrame(rows)
