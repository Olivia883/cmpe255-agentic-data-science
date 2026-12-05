---
name: data-loading
description: Load, validate, and safely split the dataset.
---

# Data Loading Skill

## Objective

Load the Titanic dataset and prepare it for machine learning
without introducing data leakage.

## Responsibilities

- Load the Titanic dataset from the local CSV file.
- Check that the dataset is not empty.
- Verify all required columns.
- Check that target values are valid.
- Select only approved input features.
- Separate features from the target.
- Create a stratified train-test split.
- Protect the hold-out dataset.

## Dataset Source

- Dataset: Titanic
- Local file: data/titanic.csv
- Expected rows: 891
- Expected columns: 15
- Target variable: survived

## Approved Features

Only the following features may be used as model inputs:

- age
- sibsp
- parch
- fare
- pclass
- sex
- embarked

## Target Variable

The target variable is survived.

- 0: Did not survive
- 1: Survived

The target is used as the classification label only.
It must not be included in the model input features.

## Forbidden Input Features

- survived
- alive
- boat
- body

These features must never be used as model inputs.

## Raw Dataset and Model Input Distinction

The original Titanic dataset may contain columns that are
not approved for model training.

The presence of a forbidden column in the original dataset
does not automatically indicate data leakage.

Data leakage occurs if a forbidden column is included
in the actual model input features.

When reviewing the task:

- Evaluate selected_model_features as the actual model inputs.
- Treat target_column as the classification label.
- Treat excluded_model_columns as unused columns.
- Check forbidden_feature_overlap for prohibited inputs.
- Check target_in_model_features for target leakage.
- Do not confuse excluded columns with selected features.
- Do not require unused columns to become model features.
- pclass is an approved feature.
- class is not an approved feature and may remain excluded.

## Dataset Splitting

- Training data: 80%
- Hold-out data: 20%
- Random state: 42
- Stratification: Required

## Validation Rules

- Training and hold-out rows must not overlap.
- Both datasets must contain both target classes.
- Class proportions should remain similar.
- All dataset rows must be accounted for.
- The hold-out dataset must remain protected.
- All selected model features must be approved.
- Forbidden features must not overlap with model inputs.
- The target must not be included in model inputs.

The initial consultation reviews the proposed loading and
splitting configuration. Actual split validation must be
performed by Python after the split is created.

## Reward Hacking Prevention

- Never include the target as an input feature.
- Never use outcome-related features.
- Never change the random seed to improve results.
- Never fit preprocessing on the full dataset.
- Never expose hold-out data before validation approval.
- Never fabricate dataset information.
- Never approve an actual protocol violation.

## Agent Decision

Review the proposed task using the supplied evidence.

Return GO if the proposed task follows the required protocol.

Return FIX-FIRST if required information is missing or
a correctable configuration problem is identified.

Return STOP if the task violates the evaluation protocol.

Base the decision on the actual selected model features,
target separation, and proposed splitting configuration.

Do not assume that a raw or excluded dataset column is
being used as a model input.

Python validation checks must still be performed.

## Response Format

Return only a valid JSON object containing:

- verdict: GO, FIX-FIRST, or STOP
- reason: A non-empty explanation supported by the evidence.

Do not include Markdown formatting or additional text.