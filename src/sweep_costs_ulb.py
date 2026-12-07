import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import load_ulb, feature_columns
from splits import make_round
from models import raw_score, calibrated_probability, make_meta_features
from metrics import alert_cost, evaluate

ROOT = Path(__file__).resolve().parent.parent
COSTS = [1, 2.5, 5, 10, 20]
SEEDS = [11, 22, 33]
ROUNDS = range(6)

df = load_ulb()
cols = feature_columns(df)
cols = [c for c in cols if c.startswith("V") or c in ("hour", "log_amount")]

X = df[cols].replace([np.inf, -np.inf], np.nan)
y = df["Class"].astype(int).to_numpy()
amount = df["Amount"].to_numpy(float)

records = []

for seed in SEEDS:
    for round_no in ROUNDS:
        model_path = ROOT / "models" / "tuned" / f"cacs_ulb_round{round_no}_seed{seed}.joblib"

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        saved = joblib.load(model_path)
        parts = make_round(df, round_no)

        Xt = saved["scaler"].transform(
            saved["imputer"].transform(X.iloc[parts.test])
        )

        probabilities = {}

        for name, model in saved["base_models"].items():
            score = raw_score(model, Xt, name)
            probabilities[name] = calibrated_probability(
                saved["base_calibrators"][name], score
            )

        meta_features = make_meta_features(
            Xt,
            probabilities,
            saved["pca"],
            saved["neighbors"],
            saved["yref"],
            saved["pref"],
            amount[parts.test]
        )

        meta_score = np.clip(
            saved["meta"].predict_proba(meta_features)[:, 1],
            1e-6, 1 - 1e-6
        )
        meta_logit = np.log(meta_score / (1 - meta_score))

        ptest = calibrated_probability(
            saved["meta_calibrator"], meta_logit
        )

        for ca in COSTS:
            alerts, total_cost, savings = alert_cost(
                y[parts.test], ptest, amount[parts.test], ca
            )

            result = evaluate(y[parts.test], ptest, alerts)
            result.update({
                "dataset": "ULB",
                "round": round_no,
                "seed": seed,
                "Ca": ca,
                "total_cost": total_cost,
                "savings": savings,
                "n_test": len(parts.test)
            })
            records.append(result)

        print(f"Completed seed={seed}, round={round_no}")

out = pd.DataFrame(records)
folder = ROOT / "results" / "tuned"
folder.mkdir(parents=True, exist_ok=True)

out.to_csv(folder / "ulb_cost_sensitivity_all.csv", index=False)

metrics = [
    "auprc", "roc_auc", "precision", "recall",
    "f1", "mcc", "total_cost", "savings"
]

summary = out.groupby("Ca")[metrics].agg(["mean", "std"])
summary.to_csv(folder / "ulb_cost_sensitivity_summary.csv")

print("\nCOST SENSITIVITY SUMMARY")
print(summary.round(5).to_string())
print("\nSaved 90 evaluations across 18 runs and five cost settings.")
