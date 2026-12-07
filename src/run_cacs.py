import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from data_utils import load_ulb, feature_columns, inspect
from splits import make_round
from models import (fit_base_models, raw_score, fit_platt, calibrated_probability,
                    competence_reference, make_meta_features, BASE_NAMES)
from metrics import alert_cost, evaluate

def run_ulb(seed=11, round_no=0, quick=False):
    df = load_ulb()
    print("Dataset inspection:", json.dumps(inspect(df, "Class"), indent=2))
    parts = make_round(df, round_no)
    cols = feature_columns(df)
    # ULB features required: V1-V28, log(1+Amount), hour. No raw Time or raw Amount.
    cols = [c for c in cols if c.startswith("V") or c in ("hour", "log_amount")]
    if quick:
        # Debug-only subset; never report these metrics.
        parts.A = parts.A[:max(1000, min(5000, len(parts.A)))]
        parts.B = parts.B[:max(300, min(1500, len(parts.B)))]
        parts.C1 = parts.C1[:max(300, min(1200, len(parts.C1)))]
        parts.C2 = parts.C2[:max(100, min(500, len(parts.C2)))]
    X = df[cols].replace([np.inf, -np.inf], np.nan)
    y = df["Class"].astype(int).to_numpy()
    amount = df["Amount"].to_numpy(float)
    # Preprocessing fitted on A only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xa = scaler.fit_transform(imputer.fit_transform(X.iloc[parts.A]))
    Xb = scaler.transform(imputer.transform(X.iloc[parts.B]))
    Xc1 = scaler.transform(imputer.transform(X.iloc[parts.C1]))
    Xc2 = scaler.transform(imputer.transform(X.iloc[parts.C2]))
    Xt = scaler.transform(imputer.transform(X.iloc[parts.test]))
        tuning_file = Path("results/ulb_tuned_parameters.json")
    calibrators, pb, pc1, pc2, pt = {}, {}, {}, {}, {}
    for name, model in models.items():
        sb = raw_score(model, Xb, name)
        calibrators[name] = fit_platt(sb, y[parts.B])
        pb[name] = calibrated_probability(calibrators[name], sb)
        pc1[name] = calibrated_probability(calibrators[name], raw_score(model, Xc1, name))
        pc2[name] = calibrated_probability(calibrators[name], raw_score(model, Xc2, name))
        pt[name] = calibrated_probability(calibrators[name], raw_score(model, Xt, name))
    pca, nn, Zref, yref, pref = competence_reference(
        Xa, Xb, y[parts.B], pb, seed=seed)
    M1 = make_meta_features(Xc1, pc1, pca, nn, yref, pref, amount[parts.C1])
    M2 = make_meta_features(Xc2, pc2, pca, nn, yref, pref, amount[parts.C2])
    Mt = make_meta_features(Xt, pt, pca, nn, yref, pref, amount[parts.test])
    ca = 5.0
    weights = np.where(y[parts.C1] == 1,
                       np.maximum(amount[parts.C1] - ca, .01*ca), ca)
    weights = weights / weights.mean()
    meta = LGBMClassifier(num_leaves=15, max_depth=4, n_estimators=300,
                          learning_rate=.05, min_child_samples=50,
                          reg_lambda=1.0, random_state=seed, n_jobs=1, verbosity=-1)
    meta.fit(M1, y[parts.C1], sample_weight=weights)
    # C2 Platt calibration of meta-learner output, unweighted.
    s2 = np.clip(meta.predict_proba(M2)[:,1], 1e-6, 1-1e-6)
    logit2 = np.log(s2/(1-s2))
    meta_cal = fit_platt(logit2, y[parts.C2])
    st = np.clip(meta.predict_proba(Mt)[:,1], 1e-6, 1-1e-6)
    logitt = np.log(st/(1-st))
    ptest = calibrated_probability(meta_cal, logitt)
    alerts, cost, savings = alert_cost(y[parts.test], ptest, amount[parts.test], ca)
    result = evaluate(y[parts.test], ptest, alerts)
    result.update({"dataset":"ULB", "round":round_no, "seed":seed,
                   "total_cost":cost, "savings":savings, "Ca":ca,
                   "n_test":len(parts.test), "quick_debug_only":bool(quick)})
Path("results/tuned").mkdir(parents=True, exist_ok=True)
pd.DataFrame([result]).to_csv(
    f"results/tuned/ulb_round{round_no}_seed{seed}.csv",
    index=False
)
Path("models/tuned").mkdir(parents=True, exist_ok=True)
    joblib.dump({"imputer":imputer,"scaler":scaler,"base_models":models,
                 "base_calibrators":calibrators,"pca":pca,"neighbors":nn,
                 "yref":yref,"pref":pref,"meta":meta,"meta_calibrator":meta_cal,
                 "feature_columns":cols},
                f"models/tuned/cacs_ulb_round{round_no}_seed{seed}.joblib")
    print(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["ulb"], default="ulb")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    a=p.parse_args()
    run_ulb(a.seed,a.round,a.quick)
