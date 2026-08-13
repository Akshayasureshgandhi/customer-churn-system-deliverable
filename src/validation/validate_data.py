"""
Phase 1: Data Validation
=========================
Loads processed_churn.csv (already cleaned/encoded upstream) and runs a
validation report WITHOUT re-doing the preprocessing pipeline.

Run:
    python src/validation/validate_data.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "processed_churn.csv"
TARGET = "churn"  # single configurable target variable


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    t0 = time.time()
    df = pd.read_csv(path)
    load_time = time.time() - t0
    print(f"[validation] Loaded {path.name} in {load_time:.2f}s")
    return df


def detect_target(df: pd.DataFrame, preferred: str = TARGET) -> str:
    if preferred in df.columns:
        return preferred
    candidates = [c for c in df.columns if "churn" in c.lower()]
    if not candidates:
        raise ValueError("No churn-like target column found. Set TARGET manually.")
    return candidates[0]


def validate(df: pd.DataFrame, target: str) -> dict:
    report = {}

    report["shape"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    report["target_column"] = target

    # missing values
    missing = df.isna().sum()
    missing = missing[missing > 0]
    report["missing_values"] = {k: int(v) for k, v in missing.items()}

    # duplicates
    report["duplicate_rows"] = int(df.duplicated().sum())

    # dtypes
    report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}

    # target distribution
    vc = df[target].value_counts(dropna=False)
    pct = (vc / len(df) * 100).round(3)
    report["target_distribution"] = {
        str(k): {"count": int(v), "pct": float(pct[k])} for k, v in vc.items()
    }
    if len(vc) == 2:
        maj, minr = vc.max(), vc.min()
        report["imbalance_ratio"] = round(maj / minr, 3)

    # infinite values (numeric cols only)
    numeric_df = df.select_dtypes(include=[np.number])
    inf_counts = np.isinf(numeric_df).sum()
    inf_counts = inf_counts[inf_counts > 0]
    report["infinite_values"] = {k: int(v) for k, v in inf_counts.items()}

    # feature variance (numeric cols, excluding target)
    var = numeric_df.drop(columns=[target], errors="ignore").var()
    zero_var = var[var == 0]
    report["zero_variance_features"] = list(zero_var.index)

    return report


def print_report(report: dict):
    print("\n" + "=" * 60)
    print("DATA VALIDATION REPORT")
    print("=" * 60)
    print(f"Rows: {report['shape']['rows']:,}  |  Columns: {report['shape']['columns']}")
    print(f"Target column: {report['target_column']}")
    print(f"Duplicate rows: {report['duplicate_rows']}")
    print(f"Missing values by column: {report['missing_values'] or 'None'}")
    print(f"Infinite values by column: {report['infinite_values'] or 'None'}")
    print(f"Zero-variance features: {report['zero_variance_features'] or 'None'}")
    print("\nTarget distribution:")
    for k, v in report["target_distribution"].items():
        print(f"  class {k}: {v['count']:,} ({v['pct']}%)")
    if "imbalance_ratio" in report:
        print(f"Imbalance ratio (majority:minority): {report['imbalance_ratio']}:1")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    df = load_data()
    target = detect_target(df)
    report = validate(df, target)
    print_report(report)

    out_path = Path(__file__).resolve().parents[2] / "models" / "data_validation_report.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to {out_path}")
