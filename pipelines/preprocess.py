"""
Preprocessing step for the churn prediction pipeline.
Runs inside a SageMaker SKLearnProcessor container.
Reads raw CSV from input path, outputs train/validation/test/baseline CSVs.
"""
import argparse
import os
import numpy as np
import pandas as pd

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-data", type=str, required=True)
    args = parser.parse_args()

    # Read raw data
    df = pd.read_csv(args.input_data)
    print(f"Input shape: {df.shape}")

    # Parse dates
    df["firstorder"] = pd.to_datetime(df["firstorder"], errors="coerce")
    df["lastorder"] = pd.to_datetime(df["lastorder"], errors="coerce")
    df["created"] = pd.to_datetime(df["created"], errors="coerce")

    # Drop rows with any nulls
    df = df.dropna()

    # Engineer date-based features
    df["first_last_days_diff"] = (df["lastorder"] - df["firstorder"]).dt.days
    df["created_first_days_diff"] = (df["created"] - df["firstorder"]).dt.days

    # Drop columns no longer needed
    df = df.drop(["custid", "created", "firstorder", "lastorder"], axis=1)

    # One-hot encode categoricals
    df = pd.get_dummies(df, prefix=["favday", "city"], columns=["favday", "city"])

    # Cast bool dummies to int (XGBoost requirement)
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    print(f"Processed shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Move target to first column for XGBoost built-in algo
    y = df.pop("retained")
    data = np.concatenate((y.values.reshape(-1, 1), df.values), axis=1)

    # Reproducible shuffle
    np.random.seed(42)
    np.random.shuffle(data)

    # 70/15/15 split
    train, validation, test = np.split(data, [int(0.7 * len(data)), int(0.85 * len(data))])

    print(f"Train: {train.shape}, Validation: {validation.shape}, Test: {test.shape}")

    # Output paths the pipeline expects
    base = "/opt/ml/processing"
    pd.DataFrame(train).to_csv(f"{base}/train/train.csv", header=False, index=False)
    pd.DataFrame(validation).to_csv(f"{base}/validation/validation.csv", header=False, index=False)
    pd.DataFrame(test).to_csv(f"{base}/test/test.csv", header=False, index=False)

    # Baseline file for Clarify (features only, with header)
    baseline_df = pd.DataFrame(data[:, 1:], columns=df.columns)
    baseline_df.to_csv(f"{base}/baseline/baseline.csv", header=True, index=False)

    print("Preprocessing complete.")
