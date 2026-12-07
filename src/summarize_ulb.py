from pathlib import Path
import pandas as pd

folder = Path("results/tuned")
files = sorted(folder.glob("ulb_round*_seed*.csv"))

if len(files) != 18:
    raise SystemExit(f"STOP: Expected 18 result files, found {len(files)}")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

if len(df) != 18:
    raise SystemExit(f"STOP: Expected 18 rows, found {len(df)}")

if df["quick_debug_only"].astype(str).str.lower().isin(["true", "1"]).any():
    raise SystemExit("STOP: A quick/debug run was found.")

if set(df["seed"].astype(int)) != {11, 22, 33}:
    raise SystemExit("STOP: Unexpected seed values.")

if set(df["round"].astype(int)) != {0, 1, 2, 3, 4, 5}:
    raise SystemExit("STOP: Unexpected round values.")

metrics = [
    "auprc", "roc_auc", "precision", "recall", "f1", "mcc",
    "total_cost", "savings"
]

df.to_csv(folder / "ulb_tuned_all_18_results.csv", index=False)

overall = pd.DataFrame({
    "metric": metrics,
    "mean": [df[m].mean() for m in metrics],
    "std": [df[m].std(ddof=1) for m in metrics]
})
overall.to_csv(folder / "ulb_tuned_overall_summary.csv", index=False)

round_summary = (
    df.groupby("round")[metrics]
      .agg(["mean", "std"])
)
round_summary.to_csv(folder / "ulb_tuned_round_summary.csv")

seed_summary = (
    df.groupby("seed")[metrics]
      .agg(["mean", "std"])
)
seed_summary.to_csv(folder / "ulb_tuned_seed_summary.csv")

print("\nSUCCESS: All 18 tuned runs aggregated.")
print("\nOVERALL MEAN AND STANDARD DEVIATION")
print(overall.to_string(index=False))

print("\nROUND SUMMARY")
print(round_summary)

print("\nSEED SUMMARY")
print(seed_summary)

print("\nFILES CREATED:")
for name in [
    "ulb_tuned_all_18_results.csv",
    "ulb_tuned_overall_summary.csv",
    "ulb_tuned_round_summary.csv",
    "ulb_tuned_seed_summary.csv"
]:
    print(folder / name)
