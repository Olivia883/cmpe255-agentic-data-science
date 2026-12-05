---
name: exploratory-data-analysis
description: Explore training data and generate useful statistical summaries and visualizations.
version: "1.0"
---

# Exploratory Data Analysis Skill

<!-- Understand the data before training models. -->

## Objective

Analyze the training portion of the Titanic dataset
to identify patterns, missing values, distributions,
and relationships between variables.

## Data Scope

Use only:

- X_train
- y_train

Do Not Access:

- X_test
- y_test
- Reserved hold-out data

## Step 1: Inspect the Dataset

<!-- Understand the dataset structure. -->

Identify:

- Number of training rows
- Number of columns
- Feature names
- Data types
- Numerical features
- Categorical features

## Step 2: Analyze Missing Values

<!-- Find incomplete information. -->

Calculate:

- Missing values per column
- Percentage of missing values per column
- Features with missing information

Report missing values without fitting an imputer
during exploratory analysis.

## Step 3: Analyze Target Distribution

Calculate The Number Of Passengers Who:

- Survived
- Did not survive

Identify whether the training dataset contains
class imbalance.

Do not change class labels or remove records
to improve model performance.

## Step 4: Analyze Numerical Features

<!-- Examine how numerical values are distributed. -->

Analyze:

- age
- sibsp
- parch
- fare

Calculate Descriptive Statistics, Including:

- Mean
- Standard deviation
- Minimum
- Maximum
- Quartiles

Generate distribution plots for numerical features.

## Step 5: Analyze Categorical Features

Examine Relationships Between Survival And:

- Passenger class
- Sex

Use training labels only.

Report observed relationships without claiming
that correlation proves causation.

## Step 6: Correlation Analysis

<!-- Examine relationships between numerical variables. -->

- Calculate a numerical correlation matrix.
- Generate a correlation heatmap.
- Identify possible relationships.
- Do not automatically remove features based on correlation.
- Do not interpret correlation as proof of causation.

## Step 7: Duplicate Analysis

- Count duplicate feature rows.
- Report possible duplicate patterns.
- Do not automatically remove passengers with
  identical feature values.

Different passengers may have similar characteristics.

## Required Visualizations

- Target class distribution
- Missing values chart
- Age distribution
- Sibling and spouse distribution
- Parent and child distribution
- Fare distribution
- Survival by passenger class
- Survival by sex
- Correlation matrix

## Generated Artifacts

- artifacts/figures/class_distribution.png
- artifacts/figures/missing_values.png
- artifacts/figures/age_distribution.png
- artifacts/figures/sibsp_distribution.png
- artifacts/figures/parch_distribution.png
- artifacts/figures/fare_distribution.png
- artifacts/figures/survival_by_class.png
- artifacts/figures/survival_by_sex.png
- artifacts/figures/correlation_matrix.png
- artifacts/reports/descriptive_statistics.csv
- artifacts/reports/eda_summary.json

## Safety Rules

<!-- EDA must not influence the reserved test set. -->

- Never analyze hold-out features or labels.
- Never fit preprocessing during EDA.
- Never modify the original training data.
- Never remove difficult examples to improve scores.
- Never fabricate statistical findings.
- Never hide missing values or class imbalance.

## Approval Criteria

Return GO when the supplied analysis summary
uses training data only.

Return FIX-FIRST when the proposed analysis
contains missing or unclear information.

Return STOP when hold-out data is used for
exploratory analysis or feature selection.

Do not claim that visualizations have been generated
before the Python agent creates them.

## Response Format

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "Exploratory analysis is restricted to the training dataset."
}