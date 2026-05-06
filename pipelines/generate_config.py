"""
Generates analysis_config.json for SageMaker Clarify at pipeline runtime.
Clarify needs to know column structure, label, facet for bias analysis,
and model output format. We build this dynamically because the column list
depends on one-hot encoding from the preprocess step.
"""
import json
import pathlib

import pandas as pd

if __name__ == "__main__":
    # Read the baseline file produced by preprocess step (has headers)
    baseline_path = "/opt/ml/processing/input/baseline/baseline.csv"
    baseline = pd.read_csv(baseline_path)
    feature_columns = list(baseline.columns)

    # Clarify expects label column included with the headers list
    headers = ["retained"] + feature_columns

    config = {
        "dataset_type": "text/csv",
        "headers": headers,
        "label": "retained",
        "label_values_or_threshold": [1],
        "facet": [
            {
                "name_or_index": "doorstep",
                "value_or_threshold": [1],
            }
        ],
        "methods": {
            "shap": {
                "baseline": "/opt/ml/processing/input/baseline/baseline.csv",
                "num_samples": 100,
                "agg_method": "mean_abs",
                "use_logit": False,
                "save_local_shap_values": True,
            },
            "pre_training_bias": {"methods": "all"},
            "post_training_bias": {"methods": "all"},
            "report": {"name": "report", "title": "Churn Model Bias and Explainability Report"},
        },
        "predictor": {
            "model_name": "placeholder",
            "instance_type": "ml.m5.xlarge",
            "initial_instance_count": 1,
            "accept_type": "text/csv",
            "content_type": "text/csv",
        },
    }

    output_dir = "/opt/ml/processing/output"
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/analysis_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"Wrote analysis_config.json with {len(headers)} columns")
    print(f"Facet: doorstep (binary, advantaged value=1)")