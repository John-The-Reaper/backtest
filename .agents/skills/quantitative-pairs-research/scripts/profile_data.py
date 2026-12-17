"""Conservative, reproducible exploratory profiling for CSV or Parquet."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def run(input_path: Path, outdir: Path, date_column=None, group_column=None, max_corr_cols=60):
    if input_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_path)
    elif input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
    else:
        raise ValueError("Expected CSV or Parquet")
    if df.empty or not df.columns.is_unique:
        raise ValueError("Data must be nonempty with unique column names")
    outdir.mkdir(parents=True, exist_ok=False)
    rows = []
    for c in df.columns:
        s = df[c]
        value = s.dropna()
        rec = {
            "column": str(c),
            "dtype": str(s.dtype),
            "rows": len(s),
            "null_count": int(s.isna().sum()),
            "null_rate": float(s.isna().mean()),
            "unique_count": int(s.nunique(dropna=True)),
            "example_value": str(value.iloc[0])[:100] if not value.empty else "",
        }
        if pd.api.types.is_numeric_dtype(s):
            rec["infinite_count"] = int(
                np.isinf(pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)).sum()
            )
        else:
            rec["infinite_count"] = 0
        rows.append(rec)
    columns = pd.DataFrame(rows)
    columns.to_csv(outdir / "column_profile.csv", index=False)
    info = {
        "file": str(input_path),
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "total_null_cells": int(df.isna().sum().sum()),
        "columns_with_any_null": columns.loc[columns.null_count > 0, "column"].tolist(),
        "warnings": [
            "EDA is not causal or predictive evidence.",
            "No imputation, winsorization or deletion was applied.",
            "Level correlations may be spurious with nonstationary series.",
        ],
    }
    if date_column is not None:
        if date_column not in df.columns:
            raise ValueError(f"Date column {date_column} was not found")
        dates = pd.to_datetime(df[date_column], errors="coerce", utc=True)
        info["invalid_dates"] = int(dates.isna().sum())
        info["min_date"] = dates.min().isoformat() if dates.notna().any() else None
        info["max_date"] = dates.max().isoformat() if dates.notna().any() else None
        if group_column:
            if group_column not in df.columns:
                raise ValueError(f"Group column {group_column} was not found")
            info["duplicate_timestamp_group_rows"] = int(
                pd.DataFrame({"date": dates, "group": df[group_column]}).duplicated().sum()
            )
        else:
            info["duplicate_timestamps"] = int(dates.duplicated().sum())
        info["warnings"].append(
            "Check trading calendar, timezone, stale observations and when fields became known."
        )
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1]:
        desc = numeric.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
        desc["missing"] = numeric.isna().sum()
        desc["skew"] = numeric.skew()
        desc["excess_kurtosis"] = numeric.kurt()
        desc.to_csv(outdir / "numeric_summary.csv", index_label="column")
        if numeric.shape[1] <= max_corr_cols:
            numeric.corr(method="pearson", min_periods=20).to_csv(
                outdir / "pearson_correlation.csv"
            )
            numeric.corr(method="spearman", min_periods=20).to_csv(
                outdir / "spearman_correlation.csv"
            )
        else:
            info["warnings"].append("Correlation matrices skipped due to column count limit.")
    (outdir / "overview.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Profile written: {outdir} ({len(df)} rows, {len(df.columns)} columns)")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--date-column")
    parser.add_argument("--group-column")
    parser.add_argument("--max-correlation-columns", type=int, default=60)
    args = parser.parse_args()
    run(args.input, args.outdir, args.date_column, args.group_column, args.max_correlation_columns)
