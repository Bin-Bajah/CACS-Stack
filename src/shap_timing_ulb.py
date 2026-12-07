import sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap
sys.path.insert(0, str(Path("src").resolve()))
from data_utils import load_ulb, feature_columns
from splits import make_round
from models import raw_score, calibrated_probability, make_meta_features

NAMES = ["p_lightgbm","p_random_forest","p_logistic_regression","p_isolation_forest",
         "c_lightgbm","c_random_forest","c_logistic_regression","c_isolation_forest",
         "prob_std","log_amount"]
df = load_ulb()
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour","log_amount")]
X = df[cols].replace([np.inf,-np.inf], np.nan)
amount = df["Amount"].to_numpy(float)
saved = joblib.load("models/tuned/cacs_ulb_round0_seed11.joblib")
pt = make_round(df, 0)
Xt = saved["scaler"].transform(saved["imputer"].transform(X.iloc[pt.test]))
amtt = amount[pt.test]
bm, cals = saved["base_models"], saved["base_calibrators"]

def score(Xp, amt):
    pr = {n: calibrated_probability(cals[n], raw_score(m, Xp, n)) for n, m in bm.items()}
    f = make_meta_features(Xp, pr, saved["pca"], saved["neighbors"], saved["yref"], saved["pref"], amt)
    s = np.clip(saved["meta"].predict_proba(f)[:,1], 1e-6, 1-1e-6)
    return calibrated_probability(saved["meta_calibrator"], np.log(s/(1-s))), f

# SHAP
_, F = score(Xt, amtt)
assert F.shape[1] == 10
sv = shap.TreeExplainer(saved["meta"]).shap_values(F)
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.DataFrame({"feature": NAMES, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
imp.to_csv("results/tuned/ulb_shap_meta_importance.csv", index=False)
print("SHAP (V0, round 0, seed 11; feature order assumed from methodology, verify against make_meta_features)")
print(imp.round(5).to_string(index=False))

# Timing, one CPU thread
for m in bm.values():
    for a in ("n_jobs","n_thread"):
        if hasattr(m, a):
            try: setattr(m, a, 1)
            except Exception: pass
saved["meta"].set_params(n_jobs=1)
rows = []
for label, n in (("single_transaction", 1), ("batch_1000", 1000)):
    xb, ab = Xt[:n], amtt[:n]
    score(xb, ab)
    ts = []
    for _ in range(10):
        t = time.perf_counter(); score(xb, ab); ts.append((time.perf_counter()-t)*1000)
    rows.append(dict(task="V0_prediction_"+label, median_ms=float(np.median(ts)), repetitions=10))
tm = pd.DataFrame(rows); tm.to_csv("results/tuned/ulb_timing_prediction.csv", index=False)
print("\nTIMING (median ms, 10 reps)"); print(tm.round(3).to_string(index=False))
