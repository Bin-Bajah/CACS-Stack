from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

root = Path("results/tuned")
out = root / "figures"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(root / "ulb_all_methods_combined.csv")

debug = df["quick_debug_only"].fillna(False).astype(str).str.lower()
df = df[~debug.isin(["true", "1", "yes"])].copy()

# Keep one copy of each V0 round/seed.
v0 = df[df.method == "V0_CACS_Stack"].drop_duplicates(
    subset=["round", "seed"], keep="first"
)
df = pd.concat(
    [v0, df[df.method != "V0_CACS_Stack"]],
    ignore_index=True
)

# Figure 1: AUPRC comparison.
metrics = df.groupby("method")[["auprc", "savings"]].mean()
order = metrics.sort_values("auprc", ascending=False).index

plt.figure(figsize=(12, 6))
plt.bar(order, metrics.loc[order, "auprc"])
plt.ylabel("Mean AUPRC")
plt.xlabel("Method")
plt.title("ULB Time-Ordered Evaluation: AUPRC by Method")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(out / "figure1_auprc_comparison.png", dpi=300)
plt.close()

# Figure 2: Cost savings comparison.
order_s = metrics.sort_values("savings", ascending=False).index

plt.figure(figsize=(12, 6))
plt.bar(order_s, metrics.loc[order_s, "savings"] * 100)
plt.ylabel("Mean cost savings (%)")
plt.xlabel("Method")
plt.title("ULB Time-Ordered Evaluation: Cost Savings by Method")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(out / "figure2_cost_savings_comparison.png", dpi=300)
plt.close()

# Figure 3: Read the multi-header cost sensitivity CSV.
cost_columns = [
    "Ca", "auprc_mean", "auprc_std", "roc_auc_mean", "roc_auc_std",
    "precision_mean", "precision_std", "recall_mean", "recall_std",
    "f1_mean", "f1_std", "mcc_mean", "mcc_std",
    "total_cost_mean", "total_cost_std", "savings_mean", "savings_std"
]

cost = pd.read_csv(
    root / "ulb_cost_sensitivity_summary.csv",
    skiprows=3,
    header=None,
    names=cost_columns
)

cost["Ca"] = pd.to_numeric(cost["Ca"], errors="coerce")
cost = cost.dropna(subset=["Ca"]).sort_values("Ca")

plt.figure(figsize=(8, 5))
plt.plot(cost["Ca"], cost["savings_mean"] * 100, marker="o")
plt.xlabel("Alert cost (Ca)")
plt.ylabel("Mean cost savings (%)")
plt.title("CACS-Stack Cost Sensitivity Analysis")
plt.xticks(cost["Ca"])
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out / "figure3_cost_sensitivity.png", dpi=300)
plt.close()

# Figure 4: Aggregate V0 confusion matrix.
required = ["tn", "fp", "fn", "tp"]

if all(c in v0.columns for c in required):
    counts = v0[required].sum()
    matrix = np.array([
        [counts["tn"], counts["fp"]],
        [counts["fn"], counts["tp"]]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix)
    ax.set_xticks([0, 1], labels=["Predicted legitimate", "Predicted fraud"])
    ax.set_yticks([0, 1], labels=["Actual legitimate", "Actual fraud"])
    ax.set_title("CACS-Stack (V0): Aggregate Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,.0f}",
                    ha="center", va="center")

    fig.colorbar(im, ax=ax, label="Transaction count")
    plt.tight_layout()
    plt.savefig(out / "figure4_v0_confusion_matrix.png", dpi=300)
    plt.close()

    pd.DataFrame(
        matrix,
        index=["Actual legitimate", "Actual fraud"],
        columns=["Predicted legitimate", "Predicted fraud"]
    ).to_csv(out / "figure4_v0_confusion_matrix.csv")

metrics.to_csv(out / "method_metric_means.csv")

print("\nFIGURES CREATED:")
for p in sorted(out.glob("*")):
    print(f"{p.name} ({p.stat().st_size:,} bytes)")
