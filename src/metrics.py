import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef, confusion_matrix)

def alert_cost(y, p, amount, ca=5.0):
    alert = (np.asarray(p) * np.asarray(amount) > ca).astype(int)
    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    missed = (y == 1) & (alert == 0)
    total = float(amount[missed].sum() + alert.sum() * ca)
    baseline = float(amount[y == 1].sum())
    savings = (baseline-total)/baseline if baseline > 0 else float("nan")
    return alert, total, savings

def evaluate(y, p, alert):
    y = np.asarray(y).astype(int); alert = np.asarray(alert).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0,1]).ravel()
    return {
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "precision": float(precision_score(y, alert, zero_division=0)),
        "recall": float(recall_score(y, alert, zero_division=0)),
        "f1": float(f1_score(y, alert, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, alert)) if len(np.unique(alert)) > 1 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }
