import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
sys.path.insert(0, str(Path("src").resolve()))
from data_utils import load_ulb, feature_columns
from splits import make_round
from models import fit_base_models, raw_score, fit_platt, calibrated_probability, competence_reference, make_meta_features
SEED, CA = 11, 5.0
sel = json.load(open("results/ulb_tuned_parameters.json"))["selected_parameters"]
df = load_ulb()
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan); y = df["Class"].astype(int).to_numpy(); amount = df["Amount"].to_numpy(float)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rows = []
for rnd in range(6):
    parts = make_round(df, rnd)
    t0 = time.perf_counter()
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    Xa = sc.fit_transform(imp.fit_transform(X.iloc[parts.A]))
    tf = lambda i: sc.transform(imp.transform(X.iloc[i]))
    Xb, Xc1, Xc2 = tf(parts.B), tf(parts.C1), tf(parts.C2)
    models = fit_base_models(Xa, y[parts.A], SEED, sel)
    cal, pb, pc1, pc2 = {}, {}, {}, {}
    for n, m in models.items():
        sb = raw_score(m, Xb, n); cal[n] = fit_platt(sb, y[parts.B]); pb[n] = calibrated_probability(cal[n], sb)
        pc1[n] = calibrated_probability(cal[n], raw_score(m, Xc1, n)); pc2[n] = calibrated_probability(cal[n], raw_score(m, Xc2, n))
    pca, nn, Zref, yref, pref = competence_reference(Xa, Xb, y[parts.B], pb, seed=SEED)
    M1 = make_meta_features(Xc1, pc1, pca, nn, yref, pref, amount[parts.C1])
    M2 = make_meta_features(Xc2, pc2, pca, nn, yref, pref, amount[parts.C2])
    w = np.where(y[parts.C1] == 1, np.maximum(amount[parts.C1] - CA, .01 * CA), CA); w = w / w.mean()
    meta = LGBMClassifier(num_leaves=15, max_depth=4, n_estimators=300, learning_rate=.05, min_child_samples=50,
                          reg_lambda=1.0, random_state=SEED, n_jobs=1, verbosity=-1)
    meta.fit(M1, y[parts.C1], sample_weight=w)
    fit_platt(logit(meta.predict_proba(M2)[:, 1]), y[parts.C2])
    secs = time.perf_counter() - t0
    rows.append(dict(round=rnd, seconds=secs, n_train=len(parts.A) + len(parts.B) + len(parts.C1) + len(parts.C2)))
    print(f"round {rnd}: {secs:.1f} s", flush=True)
out = pd.DataFrame(rows); out.to_csv("results/tuned/ulb_training_time_seed11.csv", index=False)
print("mean seconds:", round(out.seconds.mean(), 1), "| median:", round(out.seconds.median(), 1))
