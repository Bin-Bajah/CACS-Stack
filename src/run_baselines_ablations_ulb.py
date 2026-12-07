import sys
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import load_ulb, feature_columns
from splits import make_round
from models import (
    create_model, raw_score, fit_platt, calibrated_probability,
    make_meta_features, competence_reference
)
from metrics import alert_cost, evaluate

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

def cost_from_alerts(y_true, alerts, amounts, ca):
    missed = (y_true == 1) & (alerts == 0)
    total = float(amounts[missed].sum() + ca * alerts.sum())
    baseline = float(amounts[y_true == 1].sum())
    savings = (baseline - total) / baseline if baseline else 0.0
    return total, savings

def best_f1_threshold(y_true, probability):
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.argmax(f1))])

def record_result(records, method, seed, rnd, ytest, probability, alerts, amounts):
    result = evaluate(ytest, probability, alerts)
    cost, savings = cost_from_alerts(ytest, alerts, amounts, CA)
    result.update({
        "dataset": "ULB",
        "method": method,
        "seed": seed,
        "round": rnd,
        "Ca": CA,
        "total_cost": cost,
        "savings": savings
    })
    records.append(result)

records = []

for seed in SEEDS:
    for rnd in ROUNDS:
        saved_path = MODEL_DIR / f"cacs_ulb_round{rnd}_seed{seed}.joblib"
        saved = joblib.load(saved_path)
        parts = make_round(df, rnd)

        A, B, C1, C2, test = parts.A, parts.B, parts.C1, parts.C2, parts.test

        yA, yB, yC1, yC2, yt = y[A], y[B], y[C1], y[C2], y[test]
        amtC1, amtt, amtC2 = amount[C1], amount[test], amount[C2]

        def transform(indices):
            return saved["scaler"].transform(
                saved["imputer"].transform(X.iloc[indices])
            )

        XA, XB, XC1, XC2, Xt = map(transform, [A, B, C1, C2, test])

        base_models = saved["base_models"]
        calibrators = saved["base_calibrators"]

        def get_probs(models, calibrators, Xpart):
            out = {}
            for name, model in models.items():
                score = raw_score(model, Xpart, name)
                out[name] = calibrated_probability(calibrators[name], score)
            return out

        pB = get_probs(base_models, calibrators, XB)
        pC1 = get_probs(base_models, calibrators, XC1)
        pC2 = get_probs(base_models, calibrators, XC2)
        ptest = get_probs(base_models, calibrators, Xt)

        full_C1 = make_meta_features(
            XC1, pC1, saved["pca"], saved["neighbors"],
            saved["yref"], saved["pref"], amtC1
        )
        full_C2 = make_meta_features(
            XC2, pC2, saved["pca"], saved["neighbors"],
            saved["yref"], saved["pref"], amtC2
        )
        full_test = make_meta_features(
            Xt, ptest, saved["pca"], saved["neighbors"],
            saved["yref"], saved["pref"], amtt
        )

        # V0: full CACS-Stack
        p0 = calibrated_probability(
            saved["meta_calibrator"],
            np.log(
                np.clip(saved["meta"].predict_proba(full_test)[:, 1], 1e-6, 1-1e-6)
                / (1 - np.clip(saved["meta"].predict_proba(full_test)[:, 1], 1e-6, 1-1e-6))
            )
        )
        alerts0 = (p0 * amtt > CA).astype(int)
        record_result(records, "V0_CACS_Stack", seed, rnd, yt, p0, alerts0, amtt)

        # Ablations V1-V4 use the same trained meta architecture.
        meta_variants = {
            "V1_No_Competence": (slice(None), [0, 1, 2, 3, 8, 9]),
            "V2_F1_Threshold": (slice(None), list(range(10))),
            "V3_No_Cost_Weights": (slice(None), list(range(10))),
        }

        # V1: remove competence columns from the trained model input.
        # Retrain a meta learner on the reduced feature set.
        for name, columns in [("V1_No_Competence", [0,1,2,3,8,9])]:
            meta = clone(saved["meta"])
            weights = np.where(
                yC1 == 1,
                np.maximum(amtC1 - CA, 0.01 * CA),
                CA
            )
            weights = weights / weights.mean()
            meta.fit(full_C1[:, columns], yC1, sample_weight=weights)
            cal = fit_platt(
                np.log(np.clip(meta.predict_proba(full_C2[:, columns])[:,1],1e-6,1-1e-6) /
                       (1-np.clip(meta.predict_proba(full_C2[:, columns])[:,1],1e-6,1-1e-6))),
                yC2
            )
            raw = np.clip(meta.predict_proba(full_test[:, columns])[:,1],1e-6,1-1e-6)
            prob = calibrated_probability(cal, np.log(raw/(1-raw)))
            alerts = (prob * amtt > CA).astype(int)
            record_result(records, name, seed, rnd, yt, prob, alerts, amtt)

        # V2: F1 threshold selected on C2.
        threshold = best_f1_threshold(yC2, p0 if len(yC2) == len(p0) else
                                      calibrated_probability(
                                          saved["meta_calibrator"],
                                          np.log(np.clip(saved["meta"].predict_proba(full_C2)[:,1],1e-6,1-1e-6) /
                                                 (1-np.clip(saved["meta"].predict_proba(full_C2)[:,1],1e-6,1-1e-6)))
                                      ))
        alerts = (p0 >= threshold).astype(int)
        record_result(records, "V2_F1_Threshold", seed, rnd, yt, p0, alerts, amtt)

        # V3: retrain full meta learner without cost weights.
        meta = clone(saved["meta"])
        meta.fit(full_C1, yC1)
        rawC2 = np.clip(meta.predict_proba(full_C2)[:,1],1e-6,1-1e-6)
        cal = fit_platt(np.log(rawC2/(1-rawC2)), yC2)
        rawT = np.clip(meta.predict_proba(full_test)[:,1],1e-6,1-1e-6)
        prob = calibrated_probability(cal, np.log(rawT/(1-rawT)))
        alerts = (prob * amtt > CA).astype(int)
        record_result(records, "V3_No_Cost_Weights", seed, rnd, yt, prob, alerts, amtt)

        # V4: raw base and meta scores; no Platt calibration.
        raw_probs_C1 = {
            name: raw_score(model, XC1, name)
            for name, model in base_models.items()
        }
        raw_probs_C2 = {
            name: raw_score(model, XC2, name)
            for name, model in base_models.items()
        }
        raw_probs_T = {
            name: raw_score(model, Xt, name)
            for name, model in base_models.items()
        }
        fC1 = make_meta_features(XC1, raw_probs_C1, saved["pca"], saved["neighbors"], saved["yref"], saved["pref"], amtC1)
        fC2 = make_meta_features(XC2, raw_probs_C2, saved["pca"], saved["neighbors"], saved["yref"], saved["pref"], amtC2)
        fT = make_meta_features(Xt, raw_probs_T, saved["pca"], saved["neighbors"], saved["yref"], saved["pref"], amtt)
        meta = clone(saved["meta"])
        meta.fit(fC1, yC1)
        prob = np.clip(meta.predict_proba(fT)[:,1], 1e-6, 1-1e-6)
        alerts = (prob * amtt > CA).astype(int)
        record_result(records, "V4_No_Calibration", seed, rnd, yt, prob, alerts, amtt)

        # LightGBM alone
        params = PARAMS["lightgbm"]
        lgb = LGBMClassifier(
            **params, random_state=seed, n_jobs=1, verbosity=-1
        )
        lgb.fit(np.vstack([XA, XB, XC1]), np.concatenate([yA,yB,yC1]))
        pC2_lgb = lgb.predict_proba(XC2)[:,1]
        pT_lgb = lgb.predict_proba(Xt)[:,1]
        threshold = best_f1_threshold(yC2, pC2_lgb)
        record_result(
            records, "LightGBM_F1", seed, rnd, yt, pT_lgb,
            (pT_lgb >= threshold).astype(int), amtt
        )
        lgb_cal = fit_platt(
            np.log(np.clip(pC2_lgb,1e-6,1-1e-6) /
                   (1-np.clip(pC2_lgb,1e-6,1-1e-6))), yC2
        )
        pT_cal = calibrated_probability(
            lgb_cal, np.log(np.clip(pT_lgb,1e-6,1-1e-6) /
                            (1-np.clip(pT_lgb,1e-6,1-1e-6)))
        )
        record_result(
            records, "LightGBM_Cost_Rule", seed, rnd, yt, pT_cal,
            (pT_cal * amtt > CA).astype(int), amtt
        )

        # S-Stack and CS-Stack
        prob_C1 = np.column_stack([pC1[n] for n in base_models])
        prob_C2 = np.column_stack([pC2[n] for n in base_models])
        prob_T = np.column_stack([ptest[n] for n in base_models])

        for method, weighted in [("S_Stack", False), ("CS_Stack", True)]:
            meta = LogisticRegression(max_iter=2000, random_state=seed)
            if weighted:
                weights = np.where(yC1 == 1, np.maximum(amtC1-CA, 0.01*CA), CA)
                weights = weights / weights.mean()
                meta.fit(prob_C1, yC1, sample_weight=weights)
            else:
                meta.fit(prob_C1, yC1)

            rawC2 = np.clip(meta.predict_proba(prob_C2)[:,1],1e-6,1-1e-6)
            cal = fit_platt(np.log(rawC2/(1-rawC2)), yC2)
            rawT = np.clip(meta.predict_proba(prob_T)[:,1],1e-6,1-1e-6)
            prob = calibrated_probability(cal, np.log(rawT/(1-rawT)))

            if weighted:
                alerts = (prob * amtt > CA).astype(int)
            else:
                threshold = best_f1_threshold(yC2, calibrated_probability(cal, np.log(rawC2/(1-rawC2))))
                alerts = (prob >= threshold).astype(int)

            record_result(records, method, seed, rnd, yt, prob, alerts, amtt)

        print(f"Completed seed={seed}, round={rnd}")

out = pd.DataFrame(records)
out.to_csv(RESULTS / "ulb_baselines_ablations_all.csv", index=False)

metrics = ["auprc","roc_auc","precision","recall","f1","mcc","total_cost","savings"]
summary = out.groupby("method")[metrics].agg(["mean","std"])
summary.to_csv(RESULTS / "ulb_baselines_ablations_summary.csv")

print("\nBASELINE AND ABLATION SUMMARY")
print(summary.round(5).to_string())
print(f"\nSaved {len(out)} experiment records.")

