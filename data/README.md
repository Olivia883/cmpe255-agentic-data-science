# Titanic Dataset

## Overview

This project uses the Titanic dataset from the Seaborn public dataset repository to perform binary classification and predict passenger survival.

The dataset is loaded locally using Pandas to improve reproducibility and avoid requiring an internet connection during workflow execution.

## Dataset Information

| Information | Details |
|---|---|
| Dataset | Titanic |
| Total rows | 891 |
| Total columns | 15 |
| Target variable | survived |
| Classification type | Binary classification |
| Local file | data/titanic.csv |

## Dataset Source

Original Source:

https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

## Download Instructions

The raw dataset is not included in this GitHub repository.

From the project root directory, run:

```bash
mkdir -p data

curl -fL https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv -o data/titanic.csv
```

Alternatively, visit the original dataset source, download the raw CSV file, and save it as:

```text
data/titanic.csv
```

The dataset must be available at this location before starting a new experiment.

## Selected Features

Only approved features are used as model inputs.

| Feature | Type | Description |
|---|---|---|
| age | Numerical | Passenger age |
| sibsp | Numerical | Number of siblings and spouses aboard |
| parch | Numerical | Number of parents and children aboard |
| fare | Numerical | Passenger fare |
| pclass | Categorical | Passenger ticket class |
| sex | Categorical | Passenger sex |
| embarked | Categorical | Port of embarkation |

## Target Variable

The target variable is `survived`.

- 0: Passenger did not survive
- 1: Passenger survived

The target variable is used only as the classification label and is never included as a model input.

## Data Splitting

The experiment uses the following configuration:

| Configuration | Value |
|---|---|
| Training proportion | 80% |
| Hold-out proportion | 20% |
| Training rows | 712 |
| Hold-out rows | 179 |
| Random seed | 42 |
| Stratified split | Yes |
| Cross-validation folds | 5 |
| Model selection metric | F1-score |

Cross-validation is performed exclusively on the training dataset.

## Leakage Prevention

The project uses an explicit feature whitelist to prevent unauthorized features from entering the machine learning pipelines.

Forbidden Model Inputs Include:

- survived
- alive
- boat
- body

Exploratory data analysis, preprocessing, model training, cross-validation, and model selection are restricted to training data.

The hold-out dataset is released only after the validation agent approves the experiment.

## Reproducibility

The project records the following information:

- Dataset SHA-256 fingerprint
- Approved model features
- Dataset source
- Random seed
- Training and hold-out indices
- Stratification verification
- Dataset row counts

The recorded dataset fingerprint is:

```text
81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2
```

This fingerprint is calculated from the dataset's serialized Pandas representation.

Dataset metadata and split indices are available in:

```text
artifacts/reports/dataset_summary.json
artifacts/reports/split_indices.json
```

## Dataset Limitations

- The dataset represents a historical event.
- Some passenger information is missing.
- Passenger observations may not be statistically independent.
- The dataset may contain historical and sampling biases.
- Model performance may not generalize to other populations.

## Dataset Redistribution

The raw CSV is excluded from version control. Users should obtain the dataset directly from the original source and review any applicable usage and redistribution terms.