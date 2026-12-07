import glob, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

RES = "results/tuned/"
CA, B = 5.0, 1000
clean = pd.read_csv(RES + "ulb_all_methods_clean.csv")
V0 = "V0_CACS_Stack"

def sav(y, al, amt):
    base = amt[y == 1].sum()
    return (base - (amt[(y == 1) & (al == 0)].sum() + CA * al.sum())) / base

# 1. verification
maxgap = 0.0
data = {}
for f in sorted(glob.glob(RES + "predictions/preds_round*_seed*.npz")):
    m = re.search(r"round(\d)_seed(\d+)", f)
    rnd, seed = int(m.group(1)), int(m.group(2))
    d = np.load(f)
    y, amt = d["y"], d["amount"]
    out = {k.split("__")[0]: (d[k], d[k.split("__")[0] + "__alerts"]) for k in d.files if k.endswith("__prob")}
    data[(rnd, seed)] = (y, amt, out)
    for k, (p, al) in out.items():
        r = clean[(clean.method == k) & (clean["round"] == rnd) & (clean.seed == seed)]
        assert len(r) == 1, (k, rnd, seed, len(r))
        r = r.iloc[0]
        maxgap = max(maxgap, abs(average_precision_score(y, p) - r.auprc), abs(sav(y, al, amt) - r.savings))
print("files:", len(data), "| VERIFICATION max gap:", round(maxgap, 8))
if maxgap > 1e-3:
    raise SystemExit("Verification failed; stop.")

# 2. paired bootstrap
rows = []
for (rnd, seed), (y, amt, out) in sorted(data.items()):
    n = len(y)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    Y, AM = y[idx], amt[idx]
    base = (AM * (Y == 1)).sum(1)
    def boot(p, al):
        AL = al[idx]
        tot = (AM * (Y == 1) * (AL == 0)).sum(1) + CA * AL.sum(1)
        sv = np.where(base > 0, (base - tot) / np.where(base > 0, base, 1), np.nan)
        ap = np.array([average_precision_score(Y[b], p[idx[b]]) if Y[b].sum() > 0 else np.nan for b in range(B)])
        return ap, sv
    ref = boot(*out[V0])
    for k in out:
        if k == V0: continue
        ap, sv = boot(*out[k])
        for metric, dd in (("auprc", ap - ref[0]), ("savings", sv - ref[1])):
            if metric == "auprc" and k == "V2_F1_Threshold": continue
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            rows.append(dict(method=k, metric=metric, round=rnd, seed=seed, mean_diff=np.nanmean(dd), ci_low=lo, ci_high=hi))
pw = pd.DataFrame(rows)
pw.to_csv(RES + "ulb_bootstrap_per_window_final.csv", index=False)
pooled = []
for (k, metric), g in pw.groupby(["method", "metric"]):
    excl = int(((g.ci_low > 0) | (g.ci_high < 0)).sum())
    pooled.append(dict(method=k, metric=metric, mean_diff_vs_V0=g.mean_diff.mean(),
                       median_window_ci_low=g.ci_low.median(), median_window_ci_high=g.ci_high.median(),
                       windows_excluding_zero=f"{excl}/{len(g)}"))
pooled = pd.DataFrame(pooled)
pooled.to_csv(RES + "ulb_bootstrap_pooled_final.csv", index=False)
print("\nBOOTSTRAP (diff = method minus V0, 18 windows)")
print(pooled.round(4).to_string(index=False))

# 3. Wilcoxon + Holm on 6 round-averaged pairs
wl = []
for metric in ("auprc", "savings"):
    piv = clean.groupby(["method", "round"])[metric].mean().unstack(0)
    for k in piv.columns:
        if k == V0 or (metric == "auprc" and k == "V2_F1_Threshold"): continue
        d = piv[k] - piv[V0]
        if (d == 0).all(): continue
        s, p = wilcoxon(d)
        wl.append(dict(metric=metric, comparison=k + " vs V0", n_rounds=len(d), mean_diff=d.mean(), p=p))
wl = pd.DataFrame(wl)
for metric, g in wl.groupby("metric"):
    order = g.p.sort_values().index
    m = len(g); run = 0.0
    for i, ix in enumerate(order):
        run = max(run, min(1.0, (m - i) * wl.loc[ix, "p"]))
        wl.loc[ix, "holm_p"] = run
wl.to_csv(RES + "ulb_wilcoxon_holm_final.csv", index=False)
print("\nWILCOXON + HOLM (6 round pairs; min possible p = 0.03125)")
print(wl.round(4).to_string(index=False))
