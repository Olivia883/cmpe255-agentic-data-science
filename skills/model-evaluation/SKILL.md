---
name: model-evaluation
description: Perform honest final hold-out evaluation using multiple classification metrics.
version: "1.0"
---

# Model Evaluation Skill

<!-- Measure final performance without further training. -->

## Objective

Evaluate the previously selected classification
model and baseline using the reserved hold-out
dataset.

The hold-out dataset must remain independent
from model development.

## Step 1: Check Validation Approval

Before Evaluation:

- Confirm that validation verdict is GO.
- Confirm that the selected model is recorded.
- Confirm that the baseline is available.
- Confirm that both pipelines are fitted.
- Confirm that model selection is locked.

If validation fails, stop evaluation.

## Step 2: Protect Final Models

<!-- Save models before viewing test performance. -->

Save The Fitted:

- DummyClassifier baseline
- Selected candidate model

Do not change model parameters after saving.

## Step 3: Reserve Hold-out Access

- Require the persistent hold-out evaluation lock.
- Allow only one authorized hold-out release per run.
- Do not repeatedly evaluate different candidates.
- Do not remove the lock to improve model scores.

The lock helps prevent accidental reuse.
It is not a complete security boundary.

## Step 4: Generate Predictions

Use Fitted Pipelines To Generate:

- Predicted class labels
- Predicted probabilities for class 1

Use:

- predict()
- predict_proba()

Do Not Call:

- fit()
- fit_transform()
- partial_fit()

during hold-out evaluation.

## Step 5: Calculate Metrics

<!-- Report several measures of performance. -->

### Accuracy

The proportion of correct predictions.

### Precision

The proportion of predicted survivors
who actually survived.

### Recall

The proportion of actual survivors
correctly identified by the model.

### F1-Score

The harmonic mean of precision and recall.

### ROC-AUC

Measures how well the model ranks positive
examples above negative examples.

Use predicted probabilities for ROC-AUC.

Report all five metrics for both models.

## Step 6: Generate Confusion Matrices

Report:

- True positives
- True negatives
- False positives
- False negatives

Use Consistent Class Ordering:

- Class 0: Did not survive
- Class 1: Survived

Generate a confusion matrix for each model.

## Step 7: Generate Classification Reports

Report Class-Level:

- Precision
- Recall
- F1-score
- Support

Use zero_division=0 when required.

## Step 8: Generate Visualizations

Create:

- Baseline confusion matrix
- Selected model confusion matrix
- ROC curve comparison
- Hold-out metric comparison

## Step 9: Report Honest Results

<!-- Keep the original model selection. -->

Compare the selected model with the baseline.

If the selected model performs worse than
the baseline, report that outcome.

Do not select a different model based on
hold-out performance.

Do not tune classification thresholds
using hold-out labels.

## Generated Artifacts

- artifacts/models/dummy_baseline.joblib
- artifacts/models/<selected_model>.joblib
- artifacts/reports/holdout_evaluation.lock
- artifacts/reports/holdout_metrics.csv
- artifacts/reports/holdout_evaluation.json
- artifacts/figures/dummy_baseline_confusion_matrix.png
- artifacts/figures/<selected_model>_confusion_matrix.png
- artifacts/figures/roc_curves.png
- artifacts/figures/holdout_model_comparison.png

## Safety Rules

- Never train on hold-out data.
- Never refit preprocessing on hold-out data.
- Never change model selection after evaluation.
- Never adjust thresholds using hold-out results.
- Never hide unfavorable results.
- Never fabricate metrics.
- Never reuse the hold-out for model development.

## Approval Criteria

Return GO when the supplied context confirms
validation approval, locked model selection,
and prediction-only evaluation.

Return FIX-FIRST when required evaluation
information is missing.

Return STOP when validation fails or the proposed
evaluation includes training, tuning, or model selection.

The Python agent performs the actual hold-out
release and metric calculations after approval.

## Response Format

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "Final evaluation is restricted to the approved baseline and selected fitted model."
}