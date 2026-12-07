import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import load_ulb, feature_columns
from splits import make_round
from models import raw_score, fit_platt, calibrated_probability, make_meta_features

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "tuned"
RES = ROOT / "results" / "tuned"
PRED = RES / "predictions"
PRED.mkdir(exist_ok=True)
SEEDS = [int(s) for s in sys.argv[1:]] or [11, 22, 33]
CA, B = 5.0, 1000
LGB = dict(n_estimators=400, num_leaves=63, learning_rate=0.05)

df = load_ulb()
cols = [c for c in feature_columns(df) if c.startswith("V") or c in ("hour", "log_amount")]
X = df[cols].replace([np.inf, -np.inf], np.nan)
y = df["Class"].astype(int).to_numpy()
amount = df["Amount"].to_numpy(float)

def clip(p): return np.clip(p, 1e-6, 1 - 1e-6)
def logit(p): p = clip(p); return np.log(p / (1 - p))
def f1_thr(yt, p):
    pr, rc, th = precision_recall_curve(yt, p)
    if len(th) == 0: return 0.5
    return float(th[int(np.argmax(2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)))])
def wts(yc, amt):
    w = np.where(yc == 1, np.maximum(amt - CA, 0.01 * CA), CA)
    return w / w.mean()
def savings(yt, al, amt):
    base = amt[yt == 1].sum()
    tot = amt[(yt == 1) & (al == 1) & (al == 0)].sum() + CA * al.sum()
    return (base - tot) / base if base else 0.0

def build(seed, rnd):
    saved = joblib.load(MODEL_DIR / f"cacs_ulb_round{rnd}_seed{seed}.joblib")
    pt = make_round(df, rnd)
    tf = lambda idx: saved["scaler"].transform(saved["imputer"].transform(X.iloc[idx]))
    XA, XB, XC1, XC2, Xt = map(tf, [pt.A, pt.B, pt.C1, pt.C2, pt.test])
    yA, yB, yC1, yC2, yt = (y[i] for i in (pt.A, pt.B, pt.C1, pt.C2, pt.test))
    amtC1, amtC2, amtt = amount[pt.C1], amount[pt.C2], amount[pt.test]
    bm, cals = saved["base_models"], saved["base_calibrators"]
    def probs(Xp):
        return {n: calibrated_probability(cals[n], raw_score(m, Xp, n)) for n, m in bm.items()}
    pC1, pC2, pT = probs(XC1), probs(XC2), probs(Xt)
    mf = lambda Xp, pr, amt: make_meta_features(Xp, pr, saved["pca"], saved["neighbors"], saved["yref"], saved["pref"], amt)
    fC1, fC2, fT = mf(XC1, pC1, amtC1), mf(XC2, pC2, amtC2), mf(Xt, pT, amtt)
    out = {}
    mcal = saved["meta_calibrator"]
    p0C2 = calibrated_probability(mcal, logit(saved["meta"].predict_proba(fC2)[:, 1]))
    p0 = calibrated_probability(mcal, logit(saved["meta"].predict_proba(fT)[:, 1]))
    out["V0_CACS_Stack"] = (p0, (p0 * amtt > CA).astype(int))
    out["V2_F1_Threshold"] = (p0, (p0 >= f1_thr(yC2, p0C2)).astype(int))
    cols1 = [0, 1, 2, 3, 8, 9]
    m = clone(saved["meta"]); m.fit(fC1[:, cols1], yC1, sample_weight=wts(yC1, amtC1))
    cal = fit_platt(logit(m.predict_proba(fC2[:, cols1])[:, 1]), yC2)
    p = calibrated_probability(cal, logit(m.predict_proba(fT[:, cols1])[:, 1]))
    out["V1_No_Competence"] = (p, (p * amtt > CA).astype(int))
    m = clone(saved["meta"]); m.fit(fC1, yC1)
    cal = fit_platt(logit(m.predict_proba(fC2)[:, 1]), yC2)
    p = calibrated_probability(cal, logit(m.predict_proba(fT)[:, 1]))
    out["V3_No_Cost_Weights"] = (p, (p * amtt > CA).astype(int))
    rC1 = {n: raw_score(mm, XC1, n) for n, mm in bm.items()}
    rT = {n: raw_score(mm, Xt, n) for n, mm in bm.items()}
    g1, gT = mf(XC1, rC1, amtC1), mf(Xt, rT, amtt)
    m = clone(saved["meta"]); m.fit(g1, yC1)
    p = clip(m.predict_proba(gT)[:, 1])
    out["V4_No_Calibration"] = (p, (p * amtt > CA).astype(int))
    PC1 = np.column_stack([pC1[n] for n in bm]); PC2 = np.column_stack([pC2[n] for n in bm]); PT = np.column_stack([pT[n] for n in bm])
    for name, weighted in [("S_Stack", False), ("CS_Stack", True)]:
        m = LogisticRegression(max_iter=2000, random_state=seed)
        if weighted: m.fit(PC1, yC1, sample_weight=wts(yC1, amtC1))
        else: m.fit(PC1, yC1)
        rC2 = clip(m.predict_proba(PC2)[:, 1])
        cal = fit_platt(logit(rC2), yC2)
        p = calibrated_probability(cal, logit(m.predict_proba(PT)[:, 1]))
        if weighted: al = (p * amtt > CA).astype(int)
        else: al = (p >= f1_thr(yC2, calibrated_probability(cal, logit(rC2)))).astype(int)
        out[name] = (p, al)
    lgb = LGBMClassifier(**LGB, random_state=seed, n_jobs=1, verbosity=-1)
    lgb.fit(np.vstack([XA, XB, XC1]), np.concatenate([yA, yB, yC1]))
    lC2, lT = lgb.predict_proba(XC2)[:, 1], lgb.predict_proba(Xt)[:, 1]
    cal = fit_platt(logit(lC2), yC2)
    p = calibrated_probability(cal, logit(lT))
    out["LightGBM_Alone_Cost_Rule"] = (p, (p * amtt > CA).astype(int))
    return yt, amtt, out

clean = pd.read_csv(RES / "ulb_all_methods_clean.csv")
rows, diffs, maxgap = [], {}, 0.0
for seed in SEEDS:
    for rnd in range(6):
        yt, amtt, out = build(seed, rnd)
        np.savez_compressed(PRED / f"preds_round{rnd}_seed{seed}.npz", y=yt, amount=amtt,
                            **{f"{k}__prob": v[0] for k, v in out.items()}, **{f"{k}__alerts": v[1] for k, v in out.items()})
        for k, (p, al) in out.items():
            ref = clean[(clean.method == k) & (clean["round"] == rnd) & (clean.seed == seed)].iloc[0]
            maxgap = max(maxgap, abs(average_precision_score(yt, p) - ref.auprc), abs(savings(yt, al, amtt) - ref.savings))
        n = len(yt)
        idx = np.random.default_rng(0).integers(0, n, size=(B, n))
        Y, AM = yt[idx], amtt[idx]
        base = (AM * (Y == 1)).sum(1)
        def boot(p, al):
            AL = al[idx]
            tot = (AM * (Y == 1) * (AL == 0)).sum(1) + CA * AL.sum(1)
            sv = np.where(base > 0, (base - tot) / np.where(base > 0, base, 1), np.nan)
            ap = np.array([average_precision_score(Y[b], p[idx[b]]) if Y[b].sum() > 0 else np.nan for b in range(B)])
            return ap, sv
        ref0 = boot(*out["V0_CACS_Stack"])
        for k in out:
            if k == "V0_CACS_Stack": continue
            ap, sv = boot(*out[k])
            for metric, d in (("auprc", ap - ref0[0]), ("savings", sv - ref0[1])):
                if metric == "auprc" and k == "V2_F1_Threshold": continue
                diffs.setdefault((k, metric), []).append(d)
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                rows.append(dict(method=k, metric=metric, seed=seed, round=rnd, mean_diff=np.nanmean(d), ci_low=lo, ci_high=hi))
        print(f"done seed={seed} round={rnd}", flush=True)

pd.DataFrame(rows).to_csv(RES / "ulb_bootstrap_per_window.csv", index=False)
pooled = []
for (k, metric), lst in diffs.items():
    m = np.nanmean(np.vstack(lst), axis=0)
    lo, hi = np.percentile(m, [2.5, 97.5])
    w = [r for r in rows if r["method"] == k and r["metric"] == metric]
    excl = sum(1 for r in w if r["ci_low"] > 0 or r["ci_high"] < 0)
    pooled.append(dict(method=k, metric=metric, mean_diff_vs_V0=m.mean(), ci_low=lo, ci_high=hi, windows_excluding_zero=f"{excl}/{len(w)}"))
pd.DataFrame(pooled).to_csv(RES / "ulb_bootstrap_pooled.csv", index=False)
print("\nREPRODUCTION CHECK, max abs gap vs clean CSV:", round(maxgap, 6))
print(pd.DataFrame(pooled).round(4).to_string(index=False))
