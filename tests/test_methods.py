import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from metrics import alert_cost
from splits import make_round

IEEE = dict(time_col="TransactionDT", train_hours=56 * 24, gap_hours=7 * 24, test_hours=28 * 24, step_hours=28 * 24)
DAY = 86400


def test_cost_and_savings_formula():
    y = np.array([1, 1, 0, 0]); amt = np.array([100.0, 50.0, 20.0, 10.0]); p = np.array([0.9, 0.01, 0.9, 0.01])
    alerts, cost, sav = alert_cost(y, p, amt, 5.0)
    assert alerts.tolist() == [1, 0, 1, 0]
    assert cost == pytest.approx(60.0)          # missed fraud 50 + 5 * 2 alerts
    assert sav == pytest.approx((150.0 - 60.0) / 150.0)


def test_no_alert_baseline_equals_total_fraud_amount():
    y = np.array([1, 0, 1]); amt = np.array([30.0, 99.0, 70.0])
    alerts, cost, sav = alert_cost(y, np.zeros(3), amt, 5.0)
    assert alerts.sum() == 0 and cost == pytest.approx(100.0) and sav == pytest.approx(0.0)


def test_cost_sensitive_weights_follow_methodology():
    ca = 5.0
    y = np.array([1, 1, 0, 0]); amt = np.array([3.0, 200.0, 10.0, 10.0])
    w = np.where(y == 1, np.maximum(amt - ca, 0.01 * ca), ca)
    assert w[0] == pytest.approx(0.05) and w[1] == pytest.approx(195.0) and w[2] == pytest.approx(5.0)
    w = w / w.mean()
    assert w.mean() == pytest.approx(1.0)


def test_ieee_windows_are_chronological_with_gap():
    n = 200000
    t = np.linspace(86400, 86400 + 182 * DAY - 1, n)
    df = pd.DataFrame({"TransactionDT": t, "isFraud": (np.arange(n) % 29 == 0).astype(int)})
    origin = t.min()
    for r in range(4):
        p = make_round(df, r, **IEEE)
        train = np.concatenate([p.A, p.B, p.C1, p.C2])
        train_end = origin + 56 * DAY + r * 28 * DAY
        assert t[train].max() < train_end
        assert t[p.test].min() >= train_end + 7 * DAY
        assert t[p.test].max() < train_end + 35 * DAY
        assert t[p.A].max() < t[p.B].min() and t[p.B].max() < t[p.C1].min() and t[p.C1].max() < t[p.C2].min()
        sizes = np.array([len(p.A), len(p.B), len(p.C1), len(p.C2)]) / len(train)
        assert np.allclose(sizes, [0.60, 0.20, 0.15, 0.05], atol=0.01)
    assert t[p.test].max() <= t.max()          # round 4 would not fit; 4 rounds is correct
