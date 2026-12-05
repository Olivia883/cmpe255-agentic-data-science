---
name: preprocessing
description: Build leakage-safe preprocessing pipelines for numerical and categorical features.
version: "1.0"
---

# Preprocessing Skill

<!-- Prepare features without leaking test information. -->

## Objective

Create a reusable scikit-learn preprocessing
pipeline that handles missing values, numerical
scaling, and categorical encoding.

All learned transformations must be fitted
inside the model pipeline.

## Approved Numerical Features

- age
- sibsp
- parch
- fare

## Approved Categorical Features

- pclass
- sex
- embarked

## Step 1: Validate Features

<!-- Make sure only approved features are used. -->

- Confirm that all required features exist.
- Reject unexpected features.
- Reject duplicate feature names.
- Reject forbidden features.

Forbidden Features:

- survived
- alive
- boat
- body

## Step 2: Numerical Preprocessing

Use A Numerical Pipeline Containing:

1. SimpleImputer with strategy="median"
2. StandardScaler

### Median Imputation

Replace missing numerical values using the median
learned from the current training data.

### Standard Scaling

Scale numerical features using statistics learned
from the current training data.

## Step 3: Categorical Preprocessing

Use A Categorical Pipeline Containing:

1. SimpleImputer with strategy="most_frequent"
2. OneHotEncoder with handle_unknown="ignore"

Use sparse_output=False for compatibility with
the project's model pipelines.

### Most Frequent Imputation

Replace missing categorical values using the
most frequent category in the current training data.

### One-Hot Encoding

Convert categorical values into numerical
indicator features.

Handle unseen categories without failing.

## Step 4: Combine Transformations

<!-- Apply the correct transformation to each feature. -->

Use ColumnTransformer To Combine:

- Numerical pipeline
- Categorical pipeline

Set remainder="drop" to prevent unexpected
columns from entering the model.

## Step 5: Create an Unfitted Preprocessor

Return An Unfitted ColumnTransformer.

Do Not call:

- fit()
- fit_transform()

during this agent's preprocessing stage.

The Modeling Agent will place the preprocessor
inside each complete model pipeline.

## Step 6: Cross-Validation Safety

During Cross-Validation:

- Fit preprocessing on each training fold.
- Transform the corresponding validation fold.
- Keep validation-fold information out of fitting.

After Model Selection:

- Fit the selected pipeline on the full training set.
- Transform hold-out data using the fitted pipeline.
- Never fit preprocessing on hold-out data.

## Expected Pipeline Structure

Numerical Pipeline:

    SimpleImputer -> StandardScaler

Categorical Pipeline:

    SimpleImputer -> OneHotEncoder

Combined Pipeline:

    ColumnTransformer -> Classifier

## Generated Artifacts

- artifacts/reports/preprocessing_summary.json

## Safety Rules

<!-- Prevent preprocessing leakage. -->

- Never fit preprocessing on the full dataset.
- Never calculate imputation values from hold-out data.
- Never calculate scaling statistics from hold-out data.
- Never encode the target as an input feature.
- Never preprocess all training rows before cross-validation.
- Never add outcome-related features.
- Never modify the evaluation protocol.

## Approval Criteria

Return GO when the proposed preprocessing
strategy uses approved features and unfitted pipelines.

Return FIX-FIRST when a required transformation
or pipeline component is missing.

Return STOP when preprocessing is fitted before
the required split or outside cross-validation.

## Response Format

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "The preprocessing strategy keeps learned transformations inside model pipelines."
}