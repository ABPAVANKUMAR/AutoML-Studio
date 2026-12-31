import pandas as pd
import numpy as np


def analyze_dataset(df):
    """Generate an automatic dataset quality report."""

    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicates": int(df.duplicated().sum()),
        "missing_total": int(df.isnull().sum().sum()),
        "numerical_columns": df.select_dtypes(
            include=np.number
        ).columns.tolist(),
        "categorical_columns": df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist(),
        "missing_by_column": df.isnull().sum().to_dict(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "memory_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 3
        ),
    }

    report["complete_rows"] = int(df.dropna().shape[0])
    report["quality_score"] = round(
        100 * (1 - report["missing_total"] /
               max(1, df.size)), 2
    )

    return report


def recommend_task(df, target):
    """Recommend classification or regression."""

    if target not in df.columns:
        return "Invalid target column"

    values = df[target].dropna()
    unique_count = values.nunique()

    if unique_count < 2:
        return "Insufficient target classes"

    if pd.api.types.is_numeric_dtype(values):
        if unique_count <= 20:
            return "Classification (candidate)"
        return "Regression (candidate)"

    return "Classification (candidate)"
