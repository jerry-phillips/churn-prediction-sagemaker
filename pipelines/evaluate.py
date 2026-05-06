"""
Evaluation step for the churn prediction pipeline.
Loads the trained XGBoost model, runs it on test data,
and writes evaluation metrics to JSON for the conditional step.
"""
import json
import os
import pathlib
import pickle
import tarfile

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

if __name__ == "__main__":
    # Extract the model tarball that the training step produced
    model_path = "/opt/ml/processing/model/model.tar.gz"
    with tarfile.open(model_path) as tar:
        tar.extractall(path=".")

    # Load the XGBoost booster
    model = xgb.Booster()
    model.load_model("xgboost-model")

    # Load test data (no header, target in column 0)
    test_path = "/opt/ml/processing/test/test.csv"
    df = pd.read_csv(test_path, header=None)

    y_test = df.iloc[:, 0].values
    X_test = df.iloc[:, 1:].values

    dtest = xgb.DMatrix(X_test)
    y_proba = model.predict(dtest)
    y_pred = (y_proba > 0.5).astype(int)

    # Compute metrics
    auc = float(roc_auc_score(y_test, y_proba))
    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred))
    recall = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print(f"Test AUC: {auc:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test Precision: {precision:.4f}")
    print(f"Test Recall: {recall:.4f}")
    print(f"Test F1: {f1:.4f}")
    print(f"Confusion matrix: {cm}")

    # Report format expected by the conditional step
    report = {
        "binary_classification_metrics": {
            "auc": {"value": auc, "standard_deviation": "NaN"},
            "accuracy": {"value": accuracy, "standard_deviation": "NaN"},
            "precision": {"value": precision, "standard_deviation": "NaN"},
            "recall": {"value": recall, "standard_deviation": "NaN"},
            "f1": {"value": f1, "standard_deviation": "NaN"},
            "confusion_matrix": cm,
        }
    }

    output_dir = "/opt/ml/processing/evaluation"
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/evaluation.json", "w") as f:
        json.dump(report, f, indent=2)

    print("Evaluation complete.")