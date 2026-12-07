from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import load_ulb, feature_columns
from splits import make_round
from models import (
    create_model, raw_score, calibrated_probability,
    make_meta_features
)
from metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "tuned"
MODEL_DIR = ROOT / "models" / "tuned"

SEEDS = [11, 22, 33]
ROUNDS = range(6)
CA = 5.0

df = load_ulb()
cols = feature_columns(df)
cols = [c for c in cols if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
y = df["Class"].astype(int).to_numpy()
amount = df["Amount"].to_numpy(float)

with open(ROOT / "results" / "ulb_tuned_parameters.json") as f:
    PARAMS = json.load(f)["selected_parameters"]

def cost_result(ytrue, alerts, amounts):
    missed = (ytrue == 1) & (alerts == 0)
    cost = float(amounts[missed].sum() + CA * alerts.sum())
    baseline = float(amounts[ytrue == 1].sum())
    return cost, (baseline - cost) / baseline if baseline else 0.0

def save_record(records, method, seed, rnd, yt, prob, alerts, amtt):
    result = evaluate(yt, prob, alerts)
    cost, savings = cost_result(yt, alerts, amtt)
    result.update({
        "dataset": "ULB", "method": method,
        "seed": seed, "round": rnd, "Ca": CA,
        "total_cost": cost, "savings": savings
    })
    records.append(result)

def transform(saved, frame):
    return saved["scaler"].transform(saved["imputer"].transform(frame))

records = []

for seed in SEEDS:
    for rnd in ROUNDS:
        saved = joblib.load(
            MODEL_DIR / f"cacs_ulb_round{rnd}_seed{seed}.joblib"
        )
        parts = make_round(df, rnd)

        A, B, C1, C2, test = parts.A, parts.B, parts.C1, parts.C2, parts.test

        XA, XB, XC1, XC2, Xt = [
            transform(saved, X.iloc[i])
            for i in [A, B, C1, C2, test]
        ]

        yA, yB, yC1, yC2, yt = [
            y[i] for i in [A, B, C1, C2, test]
        ]
        amtC1, amtC2, amtt = [
            amount[i] for i in [C1, C2, test]
        ]

        # V5: remove Isolation Forest
        names = [
            "lightgbm", "random_forest", "logistic_regression"
        ]

        pC1, pC2, pT = {}, {}, {}

        for name in names:
            model = saved["base_models"][name]
            cal = saved["base_calibrators"][name]

            pC1[name] = calibrated_probability(
                cal, raw_score(model, XC1, name)
            )
            pC2[name] = calibrated_probability(
                cal, raw_score(model, XC2, name)
            )
            pT[name] = calibrated_probability(
                cal, raw_score(model, Xt, name)
            )

        def reduced_features(Xpart, probs, amt):
            Z = saved["pca"].transform(Xpart)
            _, idx = saved["neighbors"].kneighbors(Z)
            y_nb = saved["yref"][idx]

            n0 = (saved["yref"] == 0).sum()
            n1 = (saved["yref"] == 1).sum()
            ratio = min(n0 / max(n1, 1), 100)
            weights = np.where(y_nb == 1, ratio, 1.0)

            prob_matrix = np.column_stack([probs[k] for k in names])
            lc_matrix = []

            for name in names:
                p_nb = saved["pref"][name][idx]
                lc = (
                    weights * (y_nb - p_nb) ** 2
                ).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
                lc_matrix.append(lc)

            return np.column_stack([
                prob_matrix,
                np.column_stack(lc_matrix),
                prob_matrix.std(axis=1),
                np.log1p(np.maximum(amt, 0))
            ])

        fC1 = reduced_features(XC1, pC1, amtC1)
        fC2 = reduced_features(XC2, pC2, amtC2)
        fT = reduced_features(Xt, pT, amtt)

        meta = clone(saved["meta"])
        weights = np.where(
            yC1 == 1,
            np.maximum(amtC1 - CA, 0.01 * CA),
            CA
        )
        weights /= weights.mean()
        meta.fit(fC1, yC1, sample_weight=weights)

        rawC2 = np.clip(meta.predict_proba(fC2)[:, 1], 1e-6, 1-1e-6)
        from models import fit_platt
        cal = fit_platt(np.log(rawC2 / (1-rawC2)), yC2)

        rawT = np.clip(meta.predict_proba(fT)[:, 1], 1e-6, 1-1e-6)
        prob = calibrated_probability(cal, np.log(rawT / (1-rawT)))
        alerts = (prob * amtt > CA).astype(int)

        save_record(records, "V5_No_Isolation_Forest",
                    seed, rnd, yt, prob, alerts, amtt)

        # V6: refit base learners on all training partitions.
        full_train = np.concatenate([A, B, C1, C2])
        Xfull = transform(saved, X.iloc[full_train])
        yfull = y[full_train]

        refitted = {}
        for name in saved["base_models"]:
            model = create_model(name, PARAMS[name], seed)
            if name == "isolation_forest":
                model.fit(Xfull[yfull == 0])
            else:
                model.fit(Xfull, yfull)
            refitted[name] = model

        pV6 = {}
        for name, model in refitted.items():
            score = raw_score(model, Xt, name)
            pV6[name] = calibrated_probability(
                saved["base_calibrators"][name], score
            )

        fV6 = make_meta_features(
            Xt, pV6, saved["pca"], saved["neighbors"],
            saved["yref"], saved["pref"], amtt
        )

        rawT = np.clip(saved["meta"].predict_proba(fV6)[:, 1], 1e-6, 1-1e-6)
        prob = calibrated_probability(
            saved["meta_calibrator"], np.log(rawT / (1-rawT))
        )
        alerts = (prob * amtt > CA).astype(int)

        save_record(records, "V6_Refit_Base_Models",
                    seed, rnd, yt, prob, alerts, amtt)

        print(f"Completed seed={seed}, round={rnd}")

out = pd.DataFrame(records)
out.to_csv(RESULTS / "ulb_v5_v6_all.csv", index=False)

metrics = [
    "auprc", "roc_auc", "precision", "recall",
    "f1", "mcc", "total_cost", "savings"
]
summary = out.groupby("method")[metrics].agg(["mean", "std"])
summary.to_csv(RESULTS / "ulb_v5_v6_summary.csv")

print("\nV5 AND V6 SUMMARY")
print(summary.round(5).to_string())
print(f"\nSaved {len(out)} records.")
