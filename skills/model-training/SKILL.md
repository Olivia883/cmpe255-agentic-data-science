---
name: model-training
description: Train and compare classification models using reproducible and leakage-safe methods.
version: "1.0"
---

# Model Training Skill

<!-- Train models using training data only. -->

## Objective

Develop and compare machine learning models
for Titanic survival prediction.

Use a baseline model, stratified cross-validation,
and multiple evaluation metrics.

## Training Data

Use Only:

- X_train
- y_train

Do not access reserved hold-out data.

## Step 1: Create a Baseline Model

<!-- Establish a simple performance reference. -->

Model:

- DummyClassifier

Configuration:

- strategy = most_frequent

The baseline predicts the most common class.

Use the baseline to determine whether candidate
models provide meaningful improvements.

## Step 2: Create Candidate Models

### Logistic Regression

Configuration:

- max_iter = 1000
- random_state = 42

Logistic Regression provides a simple
classification model for comparison.

### Random Forest

Configuration:

- n_estimators = 100
- max_depth = 8
- min_samples_leaf = 2
- random_state = 42
- n_jobs = 1

Random Forest can learn nonlinear relationships
between features.

## Step 3: Build Complete Pipelines

<!-- Keep preprocessing and training together. -->

Each model must use a scikit-learn Pipeline.

Pipeline Structure:

1. Unfitted preprocessor
2. Classifier

Create a separate cloned preprocessor
for every model.

Do not share fitted preprocessing objects
between models or cross-validation folds.

## Step 4: Stratified Cross-Validation

Use StratifiedKFold With:

- n_splits = 5
- shuffle = True
- random_state = 42

Evaluate every model using the same
cross-validation configuration.

Fit preprocessing and the classifier using
only the current training fold.

Evaluate using the corresponding validation fold.

## Step 5: Calculate Evaluation Metrics

<!-- Do not rely on accuracy alone. -->

Required Metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

For Each Metric, Record:

- Individual fold scores
- Mean score
- Standard deviation

Use zero_division=0 for precision, recall,
and F1-score when required.

Use probability-based scores for ROC-AUC.

## Step 6: Select the Final Candidate

Primary Selection Metric:

- Mean cross-validation F1-score

Selection Rules:

1. Compare Logistic Regression and Random Forest.
2. Select the candidate with the highest mean F1-score.
3. Resolve exact ties alphabetically by model name.
4. Keep the DummyClassifier as the baseline.
5. Record the selected candidate before hold-out evaluation.

If the selected candidate does not outperform
the baseline, report that result honestly.

## Step 7: Fit Final Models

<!-- Fit only after model selection is complete. -->

Fit the following models on the full training set:

- DummyClassifier baseline
- Selected candidate model

Clone the original pipelines before fitting.

Do not fit or tune models using hold-out data.

## Reproducibility Rules

- Keep the random seed fixed.
- Keep model configurations fixed.
- Keep cross-validation settings fixed.
- Record every model's results.
- Record the model selection criteria.

## Generated Artifacts

- artifacts/reports/cross_validation_results.csv
- artifacts/reports/cross_validation_results.json
- artifacts/reports/model_selection.json

## Safety Rules

<!-- Prevent reward hacking during model development. -->

- Never train on hold-out data.
- Never tune models using hold-out results.
- Never change random seeds to obtain higher scores.
- Never report only the best-performing fold.
- Never hide poorly performing models.
- Never fabricate evaluation metrics.
- Never modify the selection metric after seeing results.
- Never repeatedly test the hold-out dataset.

## Approval Criteria

Return GO when the proposed training protocol
includes the baseline, approved candidate models,
stratified cross-validation, and required metrics.

Return FIX-FIRST when required model training
details are missing.

Return STOP when the proposed training process
uses hold-out data or dishonest model selection.

Do not claim that models have already been trained
when reviewing the proposed protocol.

## Response Format

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "The training protocol uses a baseline, stratified cross-validation, and training-only model selection."
}