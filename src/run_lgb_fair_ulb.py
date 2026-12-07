import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import load_ulb, feature_columns
from splits import make_round
from models import fit_platt, calibrated_probability
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "tuned"
OUT = ROOT / "results" / "tuned" / "ulb_lgb_fair_all.csv"
SEEDS = [11, 22, 33]
CA = 5.0
LGB = dict(n_estimators=400, num_leaves=63, learning_rate=0.05)

df = load_ulb()
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
y = df["Class"].astype(int).to_numpy()
amount = df["Amount"].to_numpy(float)

def cost_from_alerts(yt, alerts, amts):
    missed = (yt == 1) & (alerts == 0)
    total = float(amts[missed].sum() + CA * alerts.sum())
    base = float(amts[yt == 1].sum())
    return total, ((base - total) / base if base else 0.0)

def best_f1_threshold(yt, p):
    pr, rc, th = precision_recall_curve(yt, p)
    if len(th) == 0:
        return 0.5
    f1 = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)
    return float(th[int(np.argmax(f1))])

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

records = []
for seed in SEEDS:
    for rnd in range(6):
        saved = joblib.load(MODEL_DIR / f"cacs_ulb_round{rnd}_seed{seed}.joblib")
        pt = make_round(df, rnd)
        tf = lambda idx: saved["scaler"].transform(saved["imputer"].transform(X.iloc[idx]))
        XA, XB, XC1, XC2, Xt = map(tf, [pt.A, pt.B, pt.C1, pt.C2, pt.test])
        yA, yB, yC1, yC2, yt = (y[i] for i in (pt.A, pt.B, pt.C1, pt.C2, pt.test))
        amtt = amount[pt.test]

        lgb = LGBMClassifier(**LGB, random_state=seed, n_jobs=1, verbosity=-1)
        lgb.fit(np.vstack([XA, XB, XC1]), np.concatenate([yA, yB, yC1]))
        pC2 = lgb.predict_proba(XC2)[:, 1]
        pT = lgb.predict_proba(Xt)[:, 1]

        thr = best_f1_threshold(yC2, pC2)
        a = (pT >= thr).astype(int)
        r = evaluate(yt, pT, a); c, s = cost_from_alerts(yt, a, amtt)
        r.update(dataset="ULB", method="LightGBM_Alone_F1", seed=seed, round=rnd, Ca=CA, total_cost=c, savings=s)
        records.append(r)

        cal = fit_platt(logit(pC2), yC2)
        pc = calibrated_probability(cal, logit(pT))
        a = (pc * amtt > CA).astype(int)
        r = evaluate(yt, pc, a); c, s = cost_from_alerts(yt, a, amtt)
        r.update(dataset="ULB", method="LightGBM_Alone_Cost_Rule", seed=seed, round=rnd, Ca=CA, total_cost=c, savings=s)
        records.append(r)
        print(f"done seed={seed} round={rnd}", flush=True)

out = pd.DataFrame(records)
out.to_csv(OUT, index=False)
print(out.groupby("method")[["auprc", "roc_auc", "precision", "recall", "f1", "total_cost", "savings"]].agg(["mean", "std"]).round(4).T.to_string())
