"""BT-Stack replication on ULB (Marazqah Btoush et al. 2025, PeerJ CS 11:e3007).
Declared deviations: SVM fit on all frauds + <=20000 random legitimate rows of A+B;
pipeline-scaled features, no extra feature selection/PCA; hard-label stacking as in
the printed listing; XGBoost default learning rate (not stated in paper).
Outputs: ulb_bt_stack_corrected.csv (valid method), ulb_bt_stack_leakage_demo.csv (demo only)."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import load_ulb, feature_columns
from splits import make_round
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "tuned"
RES = ROOT / "results" / "tuned"
SEEDS = [int(s) for s in sys.argv[1:]] or [11]
CA = 5.0

df = load_ulb()
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
y = df["Class"].astype(int).to_numpy()
amount = df["Amount"].to_numpy(float)

def cost(yt, alerts, amts):
    missed = (yt == 1) & (alerts == 0)
    total = float(amts[missed].sum() + CA * alerts.sum())
    base = float(amts[yt == 1].sum())
    return total, ((base - total) / base if base else 0.0)

def row(method, seed, rnd, yt, prob, alerts, amts):
    r = evaluate(yt, prob, alerts)
    c, s = cost(yt, alerts, amts)
    r.update(dataset="ULB", method=method, seed=seed, round=rnd, Ca=CA, total_cost=c, savings=s)
    return r

def base_models(seed):
    return [
        DecisionTreeClassifier(max_depth=70, min_samples_split=8, min_samples_leaf=10, criterion="entropy", random_state=42),
        RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=4),
        SVC(kernel="rbf", C=1.0, gamma="scale"),
        XGBClassifier(objective="binary:logistic", max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4, verbosity=0),
        CatBoostClassifier(random_seed=42, verbose=0, thread_count=4),
        LogisticRegression(solver="liblinear", random_state=42),
    ]

corrected, leak = [], []
for seed in SEEDS:
    for rnd in range(6):
        saved = joblib.load(MODEL_DIR / f"cacs_ulb_round{rnd}_seed{seed}.joblib")
        pt = make_round(df, rnd)
        tf = lambda idx: saved["scaler"].transform(saved["imputer"].transform(X.iloc[idx]))
        XA, XB, XC1, Xt = map(tf, [pt.A, pt.B, pt.C1, pt.test])
        yA, yB, yC1, yt = (y[i] for i in (pt.A, pt.B, pt.C1, pt.test))
        amtt = amount[pt.test]
        Xtr, ytr = np.vstack([XA, XB]), np.concatenate([yA, yB])

        rng = np.random.RandomState(seed)
        fr = np.where(ytr == 1)[0]
        lg = np.where(ytr == 0)[0]
        lg = rng.choice(lg, size=min(20000, len(lg)), replace=False)
        sv_idx = np.concatenate([fr, lg])

        P_C1, P_T = [], []
        for i, m in enumerate(base_models(seed)):
            if isinstance(m, SVC):
                m.fit(Xtr[sv_idx], ytr[sv_idx])
            else:
                m.fit(Xtr, ytr)
            P_C1.append(np.asarray(m.predict(XC1)).ravel().astype(int))
            P_T.append(np.asarray(m.predict(Xt)).ravel().astype(int))
        S_C1, S_T = np.column_stack(P_C1), np.column_stack(P_T)

        # Corrected: meta fit on C1 (labels yC1), scored on test. No test labels used.
        meta = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=4)
        meta.fit(S_C1, yC1)
        prob = meta.predict_proba(S_T)[:, 1] if len(meta.classes_) == 2 else np.zeros(len(yt))
        alerts = meta.predict(S_T).astype(int)
        corrected.append(row("BT_Stack_Corrected", seed, rnd, yt, prob, alerts, amtt))

        # Leakage demonstration: printed-listing pattern (fit on y_test, predict same features). NOT a method.
        meta2 = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=1, random_state=42, n_jobs=4)
        meta2.fit(S_T, yt)
        prob2 = meta2.predict_proba(S_T)[:, 1]
        alerts2 = meta2.predict(S_T).astype(int)
        leak.append(row("BT_Stack_Printed_Listing_LEAKAGE_DEMO", seed, rnd, yt, prob2, alerts2, amtt))
        print(f"done seed={seed} round={rnd}", flush=True)

        pd.DataFrame(corrected).to_csv(RES / "ulb_bt_stack_corrected.csv", index=False)
        pd.DataFrame(leak).to_csv(RES / "ulb_bt_stack_leakage_demo.csv", index=False)

for name, rows in (("CORRECTED", corrected), ("LEAKAGE DEMO", leak)):
    d = pd.DataFrame(rows)
    print("\n" + name)
    print(d[["auprc", "roc_auc", "precision", "recall", "f1", "total_cost", "savings"]].agg(["mean", "std"]).round(4).to_string())
