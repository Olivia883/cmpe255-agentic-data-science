# cmpe255-agentic-data-science

# Titanic Dataset

## Overview

This project uses the Titanic dataset from the Seaborn public dataset repository to perform binary classification and predict passenger survival.

## Dataset Source

- Dataset: Titanic
- Original source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv
- Local file: `data/titanic.csv`
- Total rows: 891
- Total columns: 15
- Target variable: `survived`

The dataset is loaded locally using Pandas to improve reproducibility and avoid requiring an internet connection during workflow execution.

## Selected Features

The following features are used for model training:

| Feature | Type |
|---|---|
| age | Numerical |
| sibsp | Numerical |
| parch | Numerical |
| fare | Numerical |
| pclass | Categorical |
| sex | Categorical |
| embarked | Categorical |

## Target Variable

- `0`: Passenger did not survive.
- `1`: Passenger survived.

## Data Splitting

The dataset is divided using a reproducible stratified train-test split.

- Training set: 80%
- Hold-out set: 20%
- Random seed: 42
- Cross-validation: Five-fold stratified cross-validation
- Model selection metric: F1-score

## Leakage Prevention

The system uses an explicit feature whitelist to prevent target leakage.

The target variable and forbidden features, including `survived`, `alive`, `boat`, and `body`, are excluded from model inputs.

Exploratory data analysis, preprocessing, cross-validation, and model selection are performed using training data only. The hold-out dataset is reserved for final evaluation after validation approval.

## Reproducibility

The Data Loading Agent records a SHA-256 fingerprint of the loaded dataset, split indices, selected features, and splitting configuration in the generated project artifacts.

## Limitations

The dataset represents a historical event and may contain missing values, sampling limitations, and dependencies between passengers. Results should not be generalized beyond the scope of this experiment.
