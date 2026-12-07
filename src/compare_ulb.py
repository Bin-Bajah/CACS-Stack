from pathlib import Path
import pandas as pd

original_dir = Path("results")
tuned_dir = Path("results/tuned")

original_files = sorted(original_dir.glob("ulb_round*_seed*.csv"))
tuned_files = sorted(tuned_dir.glob("ulb_round*_seed*.csv"))

if len(original_files) != 18 or len(tuned_files) != 18:
    raise SystemExit(
        f"Expected 18 files in each group. "
        f"Found preliminary={len(original_files)}, tuned={len(tuned_files)}"
    )

old = pd.concat([pd.read_csv(f) for f in original_files], ignore_index=True)
new = pd.concat([pd.read_csv(f) for f in tuned_files], ignore_index=True)

keys = ["dataset", "round", "seed"]
if old.duplicated(keys).any() or new.duplicated(keys).any():
    raise SystemExit("Duplicate dataset/round/seed combinations found.")

metrics = [
    "auprc", "roc_auc", "precision", "recall",
    "f1", "mcc", "total_cost", "savings"
]

paired = old[keys + metrics].merge(
    new[keys + metrics],
    on=keys,
    suffixes=("_preliminary", "_tuned"),
    validate="one_to_one"
)

if len(paired) != 18:
    raise SystemExit(f"Only {len(paired)} matching runs found; expected 18.")

if not (old["quick_debug_only"].astype(str).str.lower() == "false").all():
    raise SystemExit("Preliminary results contain a quick/debug run.")

if not (new["quick_debug_only"].astype(str).str.lower() == "false").all():
    raise SystemExit("Tuned results contain a quick/debug run.")

summary = []
for metric in metrics:
    delta = paired[f"{metric}_tuned"] - paired[f"{metric}_preliminary"]
    summary.append({
        "metric": metric,
        "preliminary_mean": paired[f"{metric}_preliminary"].mean(),
        "tuned_mean": paired[f"{metric}_tuned"].mean(),
        "mean_change_tuned_minus_preliminary": delta.mean(),
        "std_of_paired_change": delta.std(ddof=1),
        "runs_tuned_higher": int((delta > 0).sum()),
        "runs_tuned_lower": int((delta < 0).sum()),
        "runs_equal": int((delta == 0).sum())
    })

summary = pd.DataFrame(summary)

paired.to_csv(tuned_dir / "ulb_preliminary_vs_tuned_paired.csv", index=False)
summary.to_csv(tuned_dir / "ulb_preliminary_vs_tuned_summary.csv", index=False)

print("\nPAIRED RUNS:", len(paired))
print("\nPRELIMINARY VS TUNED — ALL 18 RUNS")
print(summary.round(6).to_string(index=False))
print("\nSaved:")
print(tuned_dir / "ulb_preliminary_vs_tuned_paired.csv")
print(tuned_dir / "ulb_preliminary_vs_tuned_summary.csv")
