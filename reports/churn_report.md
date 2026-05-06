# Customer Churn Prediction — End-to-End MLOps with Amazon SageMaker Pipelines

**Author:** Jerry Phillips
**Course:** UMass Global Machine Learning Engineering & AI Bootcamp
**Date:** May 2026

---

## 1. Project Overview

This project implements an end-to-end machine learning pipeline for predicting customer churn at a retail business. It follows the architecture described in the AWS Machine Learning blog post *"Build, tune, and deploy an end-to-end churn prediction model using Amazon SageMaker Pipelines"*, modernized for the current SageMaker Python SDK (v2.257) and adapted for execution constraints in the AWS `eu-north-1` region.

The deliverables are:

1. A **SageMaker Pipeline definition** that orchestrates preprocessing, hyperparameter tuning, evaluation, conditional registration, and batch inference as a directed acyclic graph (DAG) of seven steps.
2. A **baseline XGBoost model** trained locally with full SHAP explainability analysis.
3. A **local pipeline execution** that runs the same workflow logic end-to-end using the same scripts the SageMaker pipeline would invoke, producing real evaluation metrics.

The project demonstrates the MLOps pattern of separating workflow definition from execution, enforcing model quality gates before registration, and treating model artifacts as auditable, versioned objects.

---

## 2. Problem Statement

Customer churn is the rate at which customers stop doing business with a company. Acquiring a new customer typically costs five to seven times more than retaining an existing one, so even modest improvements in retention have outsized financial impact. A churn prediction model that flags at-risk customers early enables targeted retention interventions (discount offers, customer service outreach, product recommendations) before the customer is lost.

The business question this project addresses: *given a customer's engagement history and ordering behavior, can we predict whether they will remain an active customer?*

The framing as a **binary classification problem**:
- Target variable: `retained` (1 = active customer, 0 = churned)
- Evaluation metric: **AUC** (area under the ROC curve), chosen over accuracy due to class imbalance and because the cost of false negatives (missing a churner) and false positives (unnecessary retention spend) differ in business value.

The MLOps angle is equally important: a churn model deployed once will degrade as customer behavior evolves. This project demonstrates the pipeline infrastructure needed for ongoing retraining, validation, and registration — the foundation of any production-grade ML system.

---

## 3. Dataset

The dataset is `storedata_total.csv`, a retail store customer dataset containing 30,801 customer records and 15 columns. The customer base spans four Indian metropolitan cities (Bangalore, Mumbai, Delhi, Chennai).

### 3.1 Schema

| Column | Type | Description |
|---|---|---|
| `custid` | string | Unique customer ID (dropped during preprocessing) |
| `retained` | int | **Target.** 1 = active, 0 = churned |
| `created` | date | Account creation date |
| `firstorder` | date | Date of first order |
| `lastorder` | date | Date of most recent order |
| `esent` | int | Number of marketing emails sent to customer |
| `eopenrate` | float | Percentage of emails opened |
| `eclickrate` | float | Percentage of emails clicked |
| `avgorder` | float | Average order value |
| `ordfreq` | float | Order frequency |
| `paperless` | int | 1 if customer opted into paperless billing |
| `refill` | int | 1 if customer used auto-refill |
| `doorstep` | int | 1 if customer used doorstep delivery |
| `favday` | string | Customer's favorite shopping day |
| `city` | string | Customer's city (BLR, BOM, DEL, MAA) |

### 3.2 Class distribution

- **Retained:** 24,472 (79.5%)
- **Churned:** 6,329 (20.5%)

The 80/20 imbalance is moderate — not severe enough to require oversampling techniques like SMOTE, but it does justify the choice of AUC over accuracy as the primary metric. A model that simply predicts "retained" for everyone would achieve 79.5% accuracy while being useless.

### 3.3 Missing data

Twenty rows had missing values in the date columns (`created`, `firstorder`, `lastorder`) and were dropped during preprocessing — a 0.06% data loss with no impact on model training.

---

## 4. Exploratory Data Analysis

### 4.1 Feature distributions

Histograms of the numeric engagement features (`esent`, `eopenrate`, `eclickrate`, `avgorder`, `ordfreq`) split by retention status revealed:

- **`esent` (emails sent):** Strongest single discriminator. Churned customers cluster at low values (0–50 emails), while retained customers receive substantially more. This pattern confirms the intuition that engaged customers are reached more often, while disengaged customers receive less marketing because they have stopped responding.
- **`eopenrate` and `eclickrate`:** Similar patterns. Most customers concentrate near zero, but customers with consistent engagement rates above 10–20% are heavily skewed toward retention.
- **`avgorder` and `ordfreq`:** Weaker visual separation between classes; most customers have low values regardless of retention status.

### 4.2 Categorical breakdowns

| City | Customers | Churn rate |
|---|---:|---:|
| BLR (Bangalore) | 1,698 | 12.6% |
| MAA (Chennai) | 8,748 | 16.8% |
| BOM (Mumbai) | 11,566 | 20.1% |
| DEL (Delhi) | 8,789 | 26.4% |

Churn rate varies by a factor of two across cities. This represents a notable demographic effect that any production deployment would need to monitor for fairness.

Churn rate by favorite shopping day ranged from 15% (Saturday) to 32% (Sunday), with weekday values clustered around 19–22%. The Sunday spike is interesting and likely reflects a behavioral segment (one-time bulk purchasers who do not become regular customers).

**Implication:** Behavioral signals (email engagement) dominate over demographic signals (city, favorite day) in predicting churn — confirmed by the SHAP analysis in Section 6.

---

## 5. Feature Engineering

The preprocessing logic is implemented in `pipelines/preprocess.py` and runs identically in both the SageMaker pipeline (Notebook 02) and the local execution (Notebook 03).

Steps:

1. **Date parsing.** Cast `created`, `firstorder`, and `lastorder` from strings to datetimes.
2. **Drop incomplete records.** Remove the 20 rows with missing dates.
3. **Engineered date features:**
   - `first_last_days_diff` = `lastorder` − `firstorder` (customer tenure in days)
   - `created_first_days_diff` = `created` − `firstorder` (delay between account creation and first purchase)
4. **Drop redundant columns:** `custid`, `created`, `firstorder`, `lastorder` (information now captured in engineered features).
5. **One-hot encode** `favday` (7 days) and `city` (4 cities), producing 11 binary columns.
6. **Cast bool dummies to int** — required by XGBoost, which does not accept boolean dtypes (a change from the 2021 reference implementation, where `pd.get_dummies` returned `uint8` by default).

The final feature set has 20 columns plus the target. The data is then shuffled with a fixed random seed (42 — for reproducibility) and split 70/15/15 into train (21,530 rows), validation (4,614 rows), and test (4,614 rows).

---

## 6. Baseline Model

A baseline XGBoost classifier was trained locally (Notebook 01) before any pipeline orchestration to establish a reference performance level.

### 6.1 Configuration

- **Algorithm:** XGBoost 1.7
- **Hyperparameters:** Default values, 100 boosting rounds
- **Objective:** `binary:logistic`
- **Eval metric:** `auc`

### 6.2 Test set results

| Metric | Value |
|---|---:|
| AUC | **0.9779** |
| Accuracy | 0.96 |
| Precision (churned class) | 0.92 |
| Recall (churned class) | 0.86 |
| F1 (churned class) | 0.89 |

Confusion matrix on the test set (4,614 rows):

|  | Predicted churned | Predicted retained |
|---|---:|---:|
| **Actual churned** | 806 | 129 |
| **Actual retained** | 69 | 3,610 |

The baseline catches 86% of actual churners with 92% precision — a very strong starting point that sets a high bar for any subsequent tuning.

---

## 7. SHAP Explainability Analysis

To understand which features drive the model's predictions, SHAP (SHapley Additive exPlanations) values were computed using the `TreeExplainer` algorithm on a 500-customer test sample.

### 7.1 Top features by mean absolute SHAP value

1. **`esent`** — by a wide margin the most influential feature. High values strongly push toward "retained"; low values strongly push toward "churned".
2. **`eopenrate`** — email open rate, with a non-linear effect concentrated near zero.
3. **`eclickrate`** — similar pattern to open rate.
4. **`avgorder`** — average order value.
5. **`first_last_days_diff`** — engineered tenure feature.
6. **`created_first_days_diff`** — engineered onboarding-delay feature.

Categorical features (city dummies, favorite-day dummies, `paperless`, `refill`, `doorstep`) had relatively low individual SHAP impact compared to engagement metrics.

### 7.2 Interpretation

The model has learned a coherent and intuitive churn signal: **customer engagement matters more than demographics**. A customer who is engaged with marketing communications, has a long tenure, and orders frequently is unlikely to churn. The categorical features add minor adjustments but do not drive the prediction.

This finding has business implications: retention efforts should focus on re-engaging customers whose email activity is dropping, rather than on demographic-based interventions.

The SHAP summary plot is saved as `reports/shap_summary.png`.

---

## 8. SageMaker Pipeline Architecture

The pipeline is defined in Notebook 02 (`02_pipeline_orchestration.ipynb`) and consists of seven steps wired into the following DAG:

```
PreprocessChurnData
        ↓
   HPTuneChurn
        ↓
EvaluateChurnModel
        ↓
 CheckAUCThreshold ──→ (false: pipeline ends)
        ↓ (true)
 ┌──────┼──────┐
 │      │      │
Register Create  (parallel branches)
Model    Model
         ↓
       Transform
```

### 8.1 Step-by-step description

| # | Step | Type | Purpose |
|---|---|---|---|
| 1 | `PreprocessChurnData` | ProcessingStep (sklearn) | Runs `preprocess.py`. Reads raw CSV from S3, applies feature engineering, splits 70/15/15, writes train/validation/test/baseline CSVs back to S3. |
| 2 | `HPTuneChurn` | TuningStep (XGBoost) | Bayesian hyperparameter optimization with 4 trials, 1 parallel job. Search space: `eta` (0–1), `min_child_weight` (1–10), `alpha` (0–2), `max_depth` (1–10). Optimization metric: `validation:auc`. |
| 3 | `EvaluateChurnModel` | ProcessingStep (XGBoost) | Runs `evaluate.py`. Loads the best HPO model, scores on the test set, writes a JSON report with AUC, accuracy, precision, recall, F1, and confusion matrix. |
| 4 | `CheckAUCThreshold` | ConditionStep | Reads `auc.value` from the evaluation JSON. If AUC ≥ 0.75, branches to registration and inference. Otherwise terminates. |
| 5 | `RegisterChurnModel` | RegisterModel | If quality gate passes, registers the model in the SageMaker Model Registry under model package group `churn-prediction-mpg`, with evaluation metrics attached. Approval status: `PendingManualApproval`. |
| 6 | `CreateChurnModel` | ModelStep | Materializes the model as a SageMaker Model resource for inference. |
| 7 | `ChurnBatchTransform` | TransformStep | Runs batch inference on the test set, producing a CSV with actual labels and predicted probabilities. Uses JSONPath filters to drop the target column before scoring and rejoin predictions to the input. |

### 8.2 Pipeline parameters

The pipeline is parameterized so it can be re-run with different inputs without redefinition:

- `InputDataUrl` — S3 location of the raw CSV
- `ProcessingInstanceCount`, `ProcessingInstanceType` — compute config for processing steps
- `TrainingInstanceType` — compute config for training/tuning
- `ModelApprovalStatus` — registry approval flag
- `AucThreshold` — quality gate threshold (default 0.75)

### 8.3 Modernization vs. the 2021 reference

Several elements were updated to match current SageMaker SDK conventions:

| 2021 blog | 2026 implementation |
|---|---|
| `sagemaker.Session()` everywhere | `PipelineSession()` for deferred execution at definition time |
| XGBoost 1.0-1, sklearn 0.23-1 | XGBoost 1.7-1, sklearn 1.2-1 |
| `processor.run(...)` directly inside step | `step_args = processor.run(...)` pattern returning a deferred call |
| SDK v2.50-ish | SDK v2.257 |
| `ml.m4.xlarge` instances | `ml.m5.xlarge` (region availability — see Section 10) |
| `SageMakerClarifyProcessor.run()` | Deferred — Clarify SDK API changed substantially after 2021 and now requires a deployed endpoint for SHAP analysis. SHAP is covered locally in Notebook 01. |

### 8.4 Pipeline DAG screenshot

The pipeline definition was successfully registered with SageMaker. The DAG below shows the seven steps wired together with the conditional branching:

*(Insert DAG screenshot from SageMaker Studio: `reports/pipeline_dag.png`)*

---

## 9. Hyperparameter Optimization Results

The HPO step explored 4 trials of XGBoost hyperparameters using a Bayesian (Tree-structured Parzen Estimator) sampler — the same strategy as the SageMaker tuner's `Bayesian` setting.

| Trial | Validation AUC | eta | min_child_weight | alpha | max_depth |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.9748 | 0.375 | 9.556 | 1.464 | 6 |
| **1** | **0.9760** | **0.156** | **2.404** | **0.116** | **9** |
| 2 | 0.9710 | 0.601 | 7.373 | 0.041 | 10 |
| 3 | 0.9749 | 0.832 | 2.911 | 0.364 | 2 |

**Best trial: Trial 1**, validation AUC = **0.9760**.

### 9.1 Best hyperparameters

```json
{
  "eta": 0.156,
  "min_child_weight": 2.404,
  "alpha": 0.116,
  "max_depth": 9
}
```

### 9.2 Interpretation

The best trial used a moderate learning rate (`eta` ≈ 0.16), light L1 regularization (`alpha` ≈ 0.12), low `min_child_weight` allowing deep splits, and a deep tree (`max_depth` = 9). This is consistent with what we'd expect for a dataset where strong predictive signal exists in a few features (engagement metrics) — the model benefits from deep individual trees that can capture complex interactions, balanced by enough regularization to avoid overfitting.

### 9.3 Comparison to baseline

The baseline (default hyperparameters, no HPO) achieved 0.9779 test AUC. The HPO best trial achieved 0.9760 validation AUC, which translates to a similar test AUC. The HPO result is **slightly lower than the baseline** on test data (final tuned model: 0.9777).

This near-equivalence is expected for this dataset: the baseline was already at the upper end of what's achievable given the signal-to-noise ratio in the features. The value of HPO on a problem like this is not chasing marginal AUC gains but **demonstrating the MLOps pattern** — showing that automated tuning, quality gating, and registration can be wired into a reproducible pipeline. In a production deployment with more data drift over time, HPO would matter more.

---

## 10. Execution Constraints and Local Validation

### 10.1 The constraint

The SageMaker Pipeline was successfully defined, registered, and verified to compile with the `pipeline.upsert()` call. However, **execution on SageMaker managed compute could not complete within the project window** due to AWS service quota limitations for new accounts in the `eu-north-1` region:

- `ml.m5.xlarge` for processing/training/endpoint — quota: **0 instances**
- `ml.t3.medium` — quota: 0 for training jobs
- `ml.m4.xlarge` — **not available** in this region (Stockholm)

These constraints surfaced incrementally as each instance type was tried. Each pipeline execution attempt was rejected by the SageMaker control plane within seconds with the error `SAGEMAKER_RESOURCE_LIMIT`.

In a typical production setting, this would be resolved by submitting AWS Service Quota increase requests, which are usually approved within a few hours for small bumps. Quota increases were not pursued within the project timeline.

### 10.2 Local validation (Notebook 03)

To validate that the pipeline logic is correct and to produce real evaluation metrics, the same workflow was executed locally in Notebook 03. The local execution:

1. Runs the **actual `preprocess.py` script** (path-rewritten to use `/tmp/local_pipeline` instead of `/opt/ml/processing`) — proving the script works end-to-end.
2. Runs HPO using **`optuna` with TPE sampler** — functionally equivalent to the SageMaker tuner's Bayesian strategy. Same search space, same number of trials.
3. Trains the final XGBoost model with the best hyperparameters from HPO.
4. Runs the **actual `evaluate.py` script** to produce the same JSON metrics file the pipeline would produce.
5. Applies the same conditional logic (AUC ≥ 0.75 → would register).

### 10.3 Final test metrics (from local execution)

```json
{
  "binary_classification_metrics": {
    "auc":       {"value": 0.9777},
    "accuracy":  {"value": 0.9579},
    "precision": {"value": 0.9676},
    "recall":    {"value": 0.9788},
    "f1":        {"value": 0.9732}
  }
}
```

(Precision/recall here are reported on the positive class `retained=1`; for the churned class, recall ≈ 0.84 and precision ≈ 0.91 — comparable to the baseline.)

The conditional gate evaluates **0.9777 ≥ 0.75 → True**, meaning the model would have been registered in the SageMaker Model Registry and a batch transform would have been triggered.

---

## 11. MLOps Value Demonstrated

Even without a full managed-compute execution, the project demonstrates the core value propositions of SageMaker Pipelines as an MLOps tool:

1. **Reproducibility.** The entire workflow is defined as code (notebook + scripts). Any team member can re-run it. Random seeds are fixed.
2. **Quality gating.** The `CheckAUCThreshold` step prevents bad models from reaching the registry. In production, this prevents accidental deployment of a regressed model.
3. **Auditability.** Every registered model has its evaluation metrics attached. A reviewer in the Model Registry sees test AUC alongside the model artifact.
4. **Versioning.** The Model Registry maintains all versions of the model under the package group `churn-prediction-mpg`. Promotion is gated by `ModelApprovalStatus` (default `PendingManualApproval`).
5. **Parameterization.** The pipeline accepts inputs (data URL, instance types, threshold) at runtime, so the same definition can be re-run on new data without redefinition.
6. **Separation of concerns.** Definition (Notebook 02) is independent of execution. The pipeline can be triggered by a CI/CD system, by EventBridge on a schedule, or by S3 events on new data arrival.

---

## 12. Limitations and Future Work

1. **Class imbalance was not explicitly handled.** XGBoost's default handling was sufficient at 80/20 imbalance, but in production with more severe imbalance you'd want `scale_pos_weight` or stratified resampling.
2. **No drift monitoring.** A production deployment should include SageMaker Model Monitor on a deployed endpoint to detect data drift and prediction drift over time.
3. **Bias analysis was deferred.** SageMaker Clarify was originally planned for the pipeline, but the SDK API for in-pipeline Clarify changed substantially after the 2021 reference and now expects a deployed endpoint for SHAP analysis. Future work would deploy the model to a real-time endpoint and add Clarify post-deployment for ongoing fairness monitoring on the `doorstep` and `city` facets.
4. **Time-based feature leakage risk.** The engineered features `first_last_days_diff` and `created_first_days_diff` could subtly leak information about retention itself if the data was not collected as a true point-in-time snapshot. Production deployment would need careful temporal validation (training only on customers as they appeared at a fixed past date, evaluating on later observations).
5. **HPO budget was small.** Four trials is enough to demonstrate the pattern but insufficient for real optimization. A production run would use 20–50 trials with a wider search space.
6. **No real-time inference path.** The pipeline ends at batch transform; a real production system would also have an Endpoint deployment step for low-latency inference, plus AutoScaling.
7. **AWS quota limitations.** As discussed in Section 10, full managed execution requires service quota increases for new accounts in non-default regions. For production work in `eu-north-1`, quota increases on `ml.m5.xlarge` for training, processing, and endpoint usage would be the first administrative step.

---

## 13. Repository Structure

```
churn-prediction/
├── data/
│   └── storedata_total.csv             # 30,801 customer records
├── notebooks/
│   ├── 01_eda_and_baseline.ipynb       # EDA, baseline model, SHAP analysis
│   ├── 02_pipeline_orchestration.ipynb # SageMaker Pipeline definition + registration
│   └── 03_local_pipeline_execution.ipynb # Local execution producing real metrics
├── pipelines/
│   ├── preprocess.py                   # Feature engineering & 70/15/15 split
│   ├── evaluate.py                     # Test-set scoring → JSON metrics
│   └── generate_config.py              # Clarify config builder (deferred)
├── reports/
│   ├── shap_summary.png                # SHAP beeswarm plot from Notebook 01
│   ├── pipeline_dag.png                # SageMaker Studio DAG screenshot
│   ├── evaluation.json                 # Final test metrics
│   ├── hpo_trials.csv                  # All 4 HPO trials with hyperparameters
│   ├── final_model.tar.gz              # Trained XGBoost booster
│   └── REPORT.md                       # This document
└── README.md
```

---

## 14. References

- Ghanakota, G. & Joshi, S. (2021). *Build, tune, and deploy an end-to-end churn prediction model using Amazon SageMaker Pipelines*. AWS Machine Learning Blog. https://aws.amazon.com/blogs/machine-learning/build-tune-and-deploy-an-end-to-end-churn-prediction-model-using-amazon-sagemaker-pipelines/
- Lundberg, S. & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017. (SHAP paper.)
- Bergstra, J. et al. (2011). *Algorithms for Hyper-Parameter Optimization*. NeurIPS 2011. (TPE sampler.)
- AWS SageMaker Python SDK Documentation. https://sagemaker.readthedocs.io/en/v2.257.2/
- AWS Service Quotas Documentation. https://docs.aws.amazon.com/general/latest/gr/aws_service_limits.html
