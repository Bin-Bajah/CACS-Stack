import glob, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score
RES, CA, B = "results/tuned/", 5.0, 1000
V0 = "V0_CACS_Stack"
ie = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(RES + "ieee_round*_seed11.csv"))], ignore_index=True)
assert len(ie) == 32, len(ie)
ie.to_csv(RES + "ieee_all_methods.csv", index=False)
s = ie.groupby("method")[["auprc", "roc_auc", "precision", "recall", "f1", "mcc", "total_cost", "savings"]].agg(["mean", "std"])
s.to_csv(RES + "ieee_all_methods_summary.csv")
print("IEEE-CIS summary (mean)"); print(ie.groupby("method")[["auprc", "precision", "recall", "total_cost", "savings", "train_seconds_v0"]].mean().round(4).to_string())

def sav(y, al, amt, ca=CA):
    base = amt[y == 1].sum()
    return (base - (amt[(y == 1) & (al == 0)].sum() + ca * al.sum())) / base

data, gap = {}, 0.0
for f in sorted(glob.glob(RES + "predictions_ieee/preds_round*_seed11.npz")):
    rnd = int(re.search(r"round(\d)", f).group(1)); d = np.load(f)
    y, amt = d["y"], d["amount"]
    out = {k[:-6]: (d[k], d[k[:-6] + "__alerts"]) for k in d.files if k.endswith("__prob")}
    data[rnd] = (y, amt, out)
    for k, (p, al) in out.items():
        r = ie[(ie.method == k) & (ie["round"] == rnd)].iloc[0]
        gap = max(gap, abs(average_precision_score(y, p) - r.auprc), abs(sav(y, al, amt) - r.savings))
print("\nVERIFICATION max gap:", round(gap, 8))
if gap > 1e-3: raise SystemExit("verification failed")

rows = []
for rnd, (y, amt, out) in sorted(data.items()):
    n, rng = len(y), np.random.default_rng(0)
    ap = {k: np.full(B, np.nan) for k in out}; sv = {k: np.full(B, np.nan) for k in out}
    for b in range(B):
        idx = rng.integers(0, n, n); yb, ab = y[idx], amt[idx]
        base = ab[yb == 1].sum()
        if base <= 0: continue
        for k, (p, al) in out.items():
            alb = al[idx]
            sv[k][b] = (base - (ab[(yb == 1) & (alb == 0)].sum() + CA * alb.sum())) / base
            if k != "V2_F1_Threshold": ap[k][b] = average_precision_score(yb, p[idx])
    for k in out:
        if k == V0: continue
        for m, dd in (("auprc", ap[k] - ap[V0]), ("savings", sv[k] - sv[V0])):
            if m == "auprc" and k == "V2_F1_Threshold": continue
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            rows.append(dict(method=k, metric=m, round=rnd, mean_diff=np.nanmean(dd), ci_low=lo, ci_high=hi))
    print("bootstrap round", rnd, "done", flush=True)
pw = pd.DataFrame(rows); pw.to_csv(RES + "ieee_bootstrap_per_window.csv", index=False)
pool = pw.groupby(["method", "metric"]).apply(lambda g: pd.Series(dict(
    mean_diff_vs_V0=g.mean_diff.mean(), median_ci_low=g.ci_low.median(), median_ci_high=g.ci_high.median(),
    windows_excluding_zero=f"{int(((g.ci_low > 0) | (g.ci_high < 0)).sum())}/{len(g)}")), include_groups=False).reset_index()
pool.to_csv(RES + "ieee_bootstrap_pooled.csv", index=False)
print("\nIEEE BOOTSTRAP (method minus V0, 4 windows)"); print(pool.round(4).to_string(index=False))

cs = []
for ca in (1, 2.5, 5, 10, 20):
    v = [sav(y, (out[V0][0] * amt > ca).astype(int), amt, ca) for y, amt, out in data.values()]
    tc = [amt[(y == 1) & ((out[V0][0] * amt > ca) == 0)].sum() + ca * (out[V0][0] * amt > ca).sum() for y, amt, out in data.values()]
    cs.append(dict(Ca=ca, mean_savings=np.mean(v), sd_savings=np.std(v, ddof=1), mean_total_cost=np.mean(tc)))
cs = pd.DataFrame(cs); cs.to_csv(RES + "ieee_cost_sensitivity.csv", index=False)
print("\nIEEE V0 Ca SENSITIVITY (rule-only change)"); print(cs.round(4).to_string(index=False))

ul = pd.read_csv(RES + "ulb_all_methods_clean.csv")
ulm = ul.groupby(["method", "round"])[["auprc", "savings"]].mean().reset_index(); ulm["dataset"] = "ULB"
iem = ie[["method", "round", "auprc", "savings"]].copy(); iem["dataset"] = "IEEE"
allm = pd.concat([ulm, iem], ignore_index=True)
common = ["V1_No_Competence", "V2_F1_Threshold", "V3_No_Cost_Weights", "S_Stack", "CS_Stack", "LightGBM_Alone_Cost_Rule", "LightGBM_Alone_F1"]
wl = []
for m in ("auprc", "savings"):
    pv = allm.pivot_table(index=["dataset", "round"], columns="method", values=m)
    for k in common:
        if m == "auprc" and k == "V2_F1_Threshold": continue
        d = (pv[k] - pv[V0]).dropna()
        st, p = wilcoxon(d)
        wl.append(dict(metric=m, comparison=k + " vs V0", n_pairs=len(d), mean_diff=d.mean(), wins_over_V0=int((d > 0).sum()), p=p))
wl = pd.DataFrame(wl)
for m, g in wl.groupby("metric"):
    run = 0.0
    for i, ix in enumerate(g.p.sort_values().index):
        run = max(run, min(1.0, (len(g) - i) * wl.loc[ix, "p"])); wl.loc[ix, "holm_p"] = run
wl.to_csv(RES + "combined_wilcoxon_holm_10pairs.csv", index=False)
print("\nCOMBINED WILCOXON + HOLM (6 ULB rounds seed-averaged + 4 IEEE rounds; min p = 0.00195)")
print(wl.round(4).to_string(index=False))
