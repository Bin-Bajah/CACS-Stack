import sys, glob, re, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path("src").resolve()))
RES = Path("results/tuned"); OUT = Path("results/app"); OUT.mkdir(parents=True, exist_ok=True)
Path("results/leaky").mkdir(exist_ok=True)
shutil.copy(RES / "ulb_bt_stack_leakage_demo.csv", "results/leaky/ulb_bt_stack_leakage_demo_LEAKY.csv")

# ---- ULB summary
from data_utils import load_ulb
raw = pd.read_csv("data/raw/creditcard.csv"); df = load_ulb()
pd.DataFrame([dict(dataset="ULB", raw_rows=len(raw), exact_duplicates_removed=int(raw.duplicated().sum()),
    rows_after_cleaning=len(df), frauds=int(df.Class.sum()), fraud_rate_pct=100 * df.Class.mean(),
    missing_cells=int(raw.isna().sum().sum()), time_span_days=(df.Time.max() - df.Time.min()) / 86400)]).to_csv(OUT / "ulb_summary.csv", index=False)
(pd.DataFrame({"period": (df.Time // 3600).astype(int), "Class": df.Class}).groupby("period").Class
   .agg(transactions="size", frauds="sum").reset_index().to_csv(OUT / "ulb_time_series.csv", index=False))
(raw.isna().sum().rename("missing").reset_index().rename(columns={"index": "column"})
   .assign(missing_pct=lambda d: 100 * d.missing / len(raw)).to_csv(OUT / "ulb_missing.csv", index=False))
del raw, df

# ---- IEEE-CIS summary
import run_ieee as R
df = R.load_ieee()
dups = int(pd.util.hash_pandas_object(df, index=False).duplicated().sum())
pd.DataFrame([dict(dataset="IEEE-CIS", raw_rows=len(df), exact_duplicates_removed=0, exact_duplicates_found=dups,
    rows_after_cleaning=len(df), frauds=int(df.isFraud.sum()), fraud_rate_pct=100 * df.isFraud.mean(),
    missing_cells=int(df.isna().sum().sum()), time_span_days=(df.TransactionDT.max() - df.TransactionDT.min()) / 86400)]).to_csv(OUT / "ieee_summary.csv", index=False)
(pd.DataFrame({"period": ((df.TransactionDT - df.TransactionDT.min()) // 86400).astype(int), "Class": df.isFraud})
   .groupby("period").Class.agg(transactions="size", frauds="sum").reset_index().to_csv(OUT / "ieee_time_series.csv", index=False))
(df.isna().sum().rename("missing").reset_index().rename(columns={"index": "column"})
   .assign(missing_pct=lambda d: 100 * d.missing / len(df)).sort_values("missing_pct", ascending=False).to_csv(OUT / "ieee_missing.csv", index=False))
del df

# ---- Cost sensitivity, all methods, from saved predictions (rule-only change; models not retrained)
COST_RULE = {"V0_CACS_Stack", "V1_No_Competence", "V3_No_Cost_Weights", "V4_No_Calibration", "CS_Stack", "LightGBM_Alone_Cost_Rule"}
rows = []
for ds, pat in (("ULB", "predictions/preds_round*_seed*.npz"), ("IEEE-CIS", "predictions_ieee/preds_round*_seed*.npz")):
    for f in sorted(glob.glob(str(RES / pat))):
        rnd, seed = map(int, re.search(r"round(\d)_seed(\d+)", f).groups())
        d = np.load(f); y, amt = d["y"], d["amount"]
        for k in [k[:-6] for k in d.files if k.endswith("__prob")]:
            p, al = d[k + "__prob"], d[k + "__alerts"]
            for ca in (1, 2.5, 5, 10, 20):
                a = (p * amt > ca).astype(int) if k in COST_RULE else al
                if ca == 5: assert np.array_equal(a, al), (ds, k, rnd, seed)
                base = amt[y == 1].sum(); tot = amt[(y == 1) & (a == 0)].sum() + ca * a.sum()
                rows.append(dict(dataset=ds, method=k, round=rnd, seed=seed, Ca=ca, total_cost=tot, savings=(base - tot) / base))
cs = pd.DataFrame(rows); cs.to_csv(OUT / "cost_sensitivity_all_methods.csv", index=False)
print(cs.groupby(["dataset", "method", "Ca"]).savings.mean().unstack("Ca").round(3).to_string())
print("files in results/app:", sorted(p.name for p in OUT.iterdir()))
