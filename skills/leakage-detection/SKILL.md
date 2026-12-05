---
name: leakage-detection
description: Detect data leakage, reward hacking, and invalid machine learning evaluation practices.
version: "1.0"
---

# Leakage Detection Skill

<!-- Protect the integrity of the experiment. -->

## Objective

Review the programmatic validation audit before
allowing access to the reserved hold-out dataset.

Reject workflows that violate the approved
evaluation protocol.

## What Is Data Leakage?

Data leakage occurs when a model receives
information that should not be available
during training or prediction.

Examples:

- Using the target as an input feature.
- Using information recorded after the outcome.
- Fitting preprocessing on the entire dataset.
- Training with hold-out data.

## What Is Reward Hacking?

Reward hacking occurs when a system improves
its reported score without honestly improving
its intended performance.

Examples:

- Changing random seeds to find better scores.
- Selecting models using hold-out results.
- Hiding unfavorable metrics.
- Reporting only the best cross-validation fold.
- Removing difficult examples to improve accuracy.

## Required Validation Checks

<!-- These checks match the Python Validation Agent. -->

### 1. Approved Features

Confirm that only approved features are used.

Reject:

- survived
- alive
- boat
- body
- Unknown features
- Duplicate feature names

### 2. No Split Overlap

Confirm that training and hold-out indices
do not overlap.

### 3. Split Configuration

Confirm:

- 80% training data
- 20% hold-out data
- Random seed of 42
- Successful stratification
- Consistent dataset row counts

### 4. Training Alignment

Confirm that training features and labels
have matching row indices.

### 5. Stratified Cross-Validation

Confirm:

- Five cross-validation folds
- No overlap within each training-validation split
- Both target classes in validation folds
- Similar target class proportions

### 6. Pipeline Integrity

Confirm that each model contains:

- A preprocessing step
- A classifier step
- A ColumnTransformer
- Approved feature columns

### 7. Unfitted Original Preprocessor

Confirm that the original preprocessing object
was not fitted before model training.

### 8. Baseline Included

Confirm that the DummyClassifier baseline
uses the most_frequent strategy.

### 9. All Metrics Reported

Confirm The Following Metrics Exist:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Confirm that fold scores are finite and valid.

Confirm that reported means and standard
deviations match the recorded fold scores.

### 10. Model Selection Integrity

Confirm that the selected candidate has the
highest mean cross-validation F1-score.

Confirm that hold-out results were not used
for model selection.

### 11. Final Models Fitted

Confirm that the baseline and selected
candidate pipelines are fitted.

### 12. Hold-out Isolation

Confirm that hold-out features, labels,
predictions, and evaluation results are
not present in the shared development state.

### 13. Training-Only EDA

Confirm that exploratory analysis was
restricted to training data.

## Leakage Probes

<!-- Intentionally test unsafe feature lists. -->

The Python agent must reject feature lists
containing the following:

1. survived
2. alive
3. boat
4. body
5. An unknown feature
6. A duplicate feature

A successful probe means the unsafe
feature list was rejected.

## Review the Validation Report

Review The Supplied:

- Validation verdict
- Individual check results
- Leakage probe results
- Failed checks
- Failed probes
- Total checks
- Passed checks

Do not approve a failed programmatic audit.

## Expected Validation Results

The Current Implementation Contains:

- 13 programmatic validation checks
- 6 intentional leakage probes
- 19 total checks and probes

These numbers describe the planned audit,
not the actual execution results.

## Generated Artifacts

- artifacts/reports/validation_report.json

## Safety Rules

- Never override failed Python checks.
- Never approve known target leakage.
- Never request hold-out features or labels.
- Never change the evaluation protocol.
- Never fabricate successful checks.
- Never hide validation failures.
- Never claim that passing these checks proves
  every possible form of leakage is absent.

## Limitations

Row-level stratification does not guarantee
independence between related passengers.

Family members or passengers with shared tickets
may appear in different dataset splits.

The validation audit reduces leakage risk but
cannot prove that every possible leakage
mechanism has been eliminated.

## Approval Criteria

Return GO only when the supplied programmatic
audit passes all required checks and probes.

Return FIX-FIRST when the audit is incomplete
or contains correctable inconsistencies.

Return STOP when leakage, reward hacking,
or a failed safety check is detected.

## Response Format

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "The supplied validation audit passes all required checks and leakage probes."
}