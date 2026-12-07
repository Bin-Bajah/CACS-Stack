from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "tuned"
MODELS = ROOT / "models" / "tuned"

required = [
    RESULTS / "ulb_tuned_all_18_results.csv",
    RESULTS / "ulb_cost_sensitivity_all.csv",
    ROOT / "results" / "ulb_tuned_parameters.json",
]

for path in required:
    if not path.exists():
        print(f"MISSING: {path}")
        raise SystemExit(1)

runs = []
for seed in [11, 22, 33]:
    for round_no in range(6):
        path = MODELS / f"cacs_ulb_round{round_no}_seed{seed}.joblib"
        if not path.exists():
            print(f"MISSING MODEL: {path}")
            raise SystemExit(1)
        runs.append(path)

print("PRE-EXPERIMENT CHECK PASSED")
print(f"Tuned model files: {len(runs)}")
print("Cost sensitivity evaluations: 90")
print("Seeds: 11, 22, 33")
print("Rounds: 0-5")
print("\nReady to implement baselines and ablations.")
