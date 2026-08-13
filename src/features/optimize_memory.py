"""
Downcasts numeric dtypes to reduce memory footprint on the ~1M-row dataset.
Does NOT change values or perform any feature engineering -- the dataset is
already processed. This is purely a memory optimization step.
"""
import numpy as np
import pandas as pd


def optimize_dtypes(df: pd.DataFrame, target: str) -> pd.DataFrame:
    before_mb = df.memory_usage(deep=True).sum() / 1e6

    for col in df.columns:
        if col == target:
            continue
        col_dtype = df[col].dtype
        if col_dtype == "float64":
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif col_dtype == "int64":
            df[col] = pd.to_numeric(df[col], downcast="integer")

    after_mb = df.memory_usage(deep=True).sum() / 1e6
    print(f"[memory] {before_mb:.1f} MB -> {after_mb:.1f} MB "
          f"({(1 - after_mb / before_mb) * 100:.1f}% reduction)")
    return df
