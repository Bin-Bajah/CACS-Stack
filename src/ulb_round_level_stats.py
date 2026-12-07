from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

path = Path("results/tuned/ulb_all_methods_combined.csv")
df = pd.read_csv(path)

# Keep normal runs; blank debug flags mean False.
debug = df["quick_debug_only"].fillna(False).astype(str).str.lower()
df = df[~debug.isin(["true", "1", "yes"])].copy()

# V0 occurs twice in the combined file. Keep the original main-run record.
v0 = df[df["method"] == "V0_CACS_Stack"]
v0 = v0.drop_duplicates(subset=["round", "seed"], keep="first")
others = df[df["method"] != "V0_CACS_Stack"]
df = pd.concat([v0, others], ignore_index=True)

metrics = ["auprc", "savings", "total_cost"]
round_means = df.groupby(["method", "round"])[metrics].mean().reset_index()

reference = "V0_CACS_Stack"
methods = sorted(m for m in round_means["method"].unique() if m != reference)
rows = []

for metric in metrics:
    ref = round_means[round_means.method == reference].set_index("round")[metric]
    metric_rows = []

    for method in methods:
        other = round_means[round_means.method == method].set_index("round")[metric]
        paired = pd.concat([ref.rename("V0"), other.rename("other")], axis=1).dropna()
        diff = paired["other"] - paired["V0"]

        if len(diff) < 2 or np.allclose(diff, 0):
            statistic, p_value = np.nan, np.nan
        else:
            result = wilcoxon(paired["other"], paired["V0"], alternative="two-sided")
            statistic, p_value = result.statistic, result.pvalue

        metric_rows.append({
            "metric": metric,
            "comparison": f"{method} vs V0",
            "rounds_paired": len(paired),
            "mean_difference_other_minus_V0": diff.mean(),
            "median_difference": diff.median(),
            "wilcoxon_statistic": statistic,
            "p_value": p_value
        })

    valid = [(i, r["p_value"]) for i, r in enumerate(metric_rows) if pd.notna(r["p_value"])]
    ordered = sorted(valid, key=lambda x: x[1])
    adjusted = {}
    running_max = 0.0

    for rank, (index, p) in enumerate(ordered):
        running_max = max(running_max, min(1.0, (len(ordered) - rank) * p))
        adjusted[index] = running_max

    for i, row in enumerate(metric_rows):
        row["holm_adjusted_p"] = adjusted.get(i, np.nan)
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv("results/tuned/ulb_round_level_wilcoxon_holm.csv", index=False)

print("RECORDS INCLUDED:", len(df))
print("\nROUND-LEVEL PAIRED COMPARISONS")
print(out.round(5).to_string(index=False))
print("\nSaved: results/tuned/ulb_round_level_wilcoxon_holm.csv")
print("Caution: six paired rounds; interpret significance cautiously.")
