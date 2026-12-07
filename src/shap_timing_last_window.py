import sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap
sys.path.insert(0, str(Path("src").resolve()))
import run_ieee as R
from data_utils import load_ulb, feature_columns
from splits import make_round
from models import raw_score, calibrated_probability, make_meta_features, BASE_NAMES
RES = "results/tuned/"
NAMES = [f"p_{n}" for n in BASE_NAMES] + [f"c_{n}" for n in BASE_NAMES] + ["prob_std", "log_amount"]

def one_thread(saved):
    for m in list(saved["base_models"].values()) + [saved["meta"]]:
        try: m.set_params(n_jobs=1)
        except Exception: pass

def analyse(tag, saved, score):
    one_thread(saved)
    _, Fm = score(None)
    sv = shap.TreeExplainer(saved["meta"]).shap_values(Fm)
    sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3: sv = sv[:, :, 1]
    imp = pd.DataFrame({"feature": NAMES, "mean_abs_shap": np.abs(sv).mean(0)})
    imp.sort_values("mean_abs_shap", ascending=False).to_csv(RES + f"{tag}_shap_meta_importance_last_window.csv", index=False)
    tot = imp.mean_abs_shap.sum()
    sh = [dict(learner=n, share=(imp.mean_abs_shap[i] + imp.mean_abs_shap[4 + i]) / tot) for i, n in enumerate(BASE_NAMES)]
    sh.append(dict(learner="prob_std + log_amount", share=(imp.mean_abs_shap[8] + imp.mean_abs_shap[9]) / tot))
    sh = pd.DataFrame(sh); sh.to_csv(RES + f"{tag}_shap_learner_share_last_window.csv", index=False)
    print(f"\n{tag} SHAP (last window, seed 11)"); print(imp.sort_values("mean_abs_shap", ascending=False).round(5).to_string(index=False))
    print(sh.round(4).to_string(index=False))
    rows = []
    for label, n in (("single_transaction", 1), ("batch_1000", 1000)):
        score(n); ts = []
        for _ in range(10):
            t = time.perf_counter(); score(n); ts.append((time.perf_counter() - t) * 1000)
        rows.append(dict(task=f"V0_prediction_{label}", median_ms=float(np.median(ts)), repetitions=10, threads=1))
    tm = pd.DataFrame(rows); tm.to_csv(RES + f"{tag}_timing_prediction_last_window.csv", index=False)
    print(tm.round(3).to_string(index=False))

# ULB, round 5
df = load_ulb()
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan); amount = df["Amount"].to_numpy(float)
s = joblib.load("models/tuned/cacs_ulb_round5_seed11.joblib")
pt = make_round(df, 5)
Xt = s["scaler"].transform(s["imputer"].transform(X.iloc[pt.test])); at = amount[pt.test]
def score_ulb(n):
    xp, ap = (Xt, at) if n is None else (Xt[:n], at[:n])
    pr = {k: calibrated_probability(s["base_calibrators"][k], raw_score(m, xp, k)) for k, m in s["base_models"].items()}
    f = make_meta_features(xp, pr, s["pca"], s["neighbors"], s["yref"], s["pref"], ap)
    q = np.clip(s["meta"].predict_proba(f)[:, 1], 1e-6, 1 - 1e-6)
    return calibrated_probability(s["meta_calibrator"], np.log(q / (1 - q))), f
analyse("ulb", s, score_ulb)
del df, X

# IEEE-CIS, round 3
df = R.load_ieee()
s = joblib.load("models/tuned/cacs_ieee_round3_seed11.joblib")
parts = R.make_round(df, 3, **R.WIN)
P = R.Prep(df, parts, s["drop_cols"])
Ft = P.full(parts.test); at = df.TransactionAmt.to_numpy(float)[parts.test]
def score_ie(n):
    fp, ap = (Ft, at) if n is None else (Ft[:n], at[:n])
    Rm = s["scaler"].transform(s["imputer"].transform(fp[:, s["top"]]))
    pr = {k: calibrated_probability(s["base_calibrators"][k], raw_score(m, fp if k == "lightgbm" else Rm, k)) for k, m in s["base_models"].items()}
    f = make_meta_features(Rm, pr, s["pca"], s["neighbors"], s["yref"], s["pref"], ap)
    q = np.clip(s["meta"].predict_proba(f)[:, 1], 1e-6, 1 - 1e-6)
    return calibrated_probability(s["meta_calibrator"], np.log(q / (1 - q))), f
analyse("ieee", s, score_ie)
