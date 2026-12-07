from pathlib import Path
import numpy as np
import pandas as pd

def load_ulb(path="data/raw/creditcard.csv"):
    df = pd.read_csv(path)
    required = {"Time", "Amount", "Class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ULB file missing required columns: {sorted(missing)}")
    df = df.drop_duplicates().copy()
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    df["hour"] = (np.floor(df["Time"].astype(float) / 3600) % 24).astype("int8")
    df["log_amount"] = np.log1p(df["Amount"].clip(lower=0)).astype("float32")
    return df

def inspect(df, target):
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "exact_duplicates": int(df.duplicated().sum()),
        "fraud_count": int((df[target] == 1).sum()),
        "legitimate_count": int((df[target] == 0).sum()),
        "fraud_rate_percent": float(df[target].mean() * 100),
    }

def feature_columns(df):
    excluded = {"Time", "Amount", "Class", "TransactionDT", "TransactionAmt", "isFraud"}
    return [c for c in df.columns if c not in excluded]
