
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from data_utils import load_ulb, feature_columns
from splits import make_round
from models import tune_base_models


def main():
    print("Loading ULB dataset...")
    df = load_ulb()

    parts = make_round(df, 0)
    cols = feature_columns(df)
    cols = [
        c for c in cols
        if c.startswith("V") or c in ("hour", "log_amount")
    ]

    X = df[cols].replace([np.inf, -np.inf], np.nan)
    y = df["Class"].astype(int).to_numpy()

    print("Preparing Part A and Part B...")
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    Xa = scaler.fit_transform(
        imputer.fit_transform(X.iloc[parts.A])
    )
    Xb = scaler.transform(
        imputer.transform(X.iloc[parts.B])
    )

    print("Starting approved hyperparameter search...")
    selected = tune_base_models(
        Xa, y[parts.A],
        Xb, y[parts.B],
        seed=11
    )

    output = {
        "dataset": "ULB",
        "tuning_round": 0,
        "tuning_seed": 11,
        "selection_metric": "Part B AUPRC",
        "selected_parameters": selected
    }

    Path("results").mkdir(exist_ok=True)

    output_path = Path("results/ulb_tuned_parameters.json")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nSELECTED PARAMETERS:")
    print(json.dumps(output, indent=2))
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
