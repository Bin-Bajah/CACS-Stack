from pathlib import Path
import pandas as pd

root = Path("results/tuned")

files = {
    "main": root / "ulb_tuned_all_18_results.csv",
    "baselines": root / "ulb_baselines_ablations_all.csv",
    "v5_v6": root / "ulb_v5_v6_all.csv",
}

frames = []

for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    if "method" not in df.columns:
        df["method"] = "V0_CACS_Stack"

    frames.append(df)
    print(f"{name}: {len(df)} records")

combined = pd.concat(frames, ignore_index=True)

combined.to_csv(root / "ulb_all_methods_combined.csv", index=False)

metrics = [
    "auprc", "roc_auc", "precision", "recall",
    "f1", "mcc", "total_cost", "savings"
]

summary = combined.groupby("method")[metrics].agg(["mean", "std"])
summary.to_csv(root / "ulb_all_methods_summary.csv")

print("\nCONSOLIDATED METHOD SUMMARY")
print(summary.round(5).to_string())
print(f"\nTotal records: {len(combined)}")
print("Saved consolidated results and summary.")
