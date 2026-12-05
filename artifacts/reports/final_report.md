# CMPE 255 - Agentic Data Science System

## 1. Project Overview

This project implements a multi-agent data science system using the Titanic dataset. The system uses SKILL.md instructions, machine learning pipelines, independent validation, and protected hold-out evaluation.

- Run ID: 20261204T063259964001Z
- Reporting mode: Reporting-only recovery from saved artifacts
- Status: reporting_recovered

## 2. System Architecture

The system consists of eight agents that perform different data science responsibilities.

| Agent | Responsibility |
|---|---|
| Supervisor Agent | Coordinates the workflow |
| Data Loading Agent | Loads and splits the dataset |
| EDA Agent | Analyzes training data |
| Preprocessing Agent | Creates preprocessing pipelines |
| Modeling Agent | Trains and compares models |
| Validation Agent | Checks protocol and leakage |
| Evaluation Agent | Evaluates the protected hold-out set |
| Reporting Agent | Generates final project artifacts |

## 3. Dataset

- Dataset: Titanic
- Source: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv
- Local path: data/titanic.csv
- Loading method: Local CSV
- Total rows: 891
- Training rows: 712
- Hold-out rows: 179
- Target: survived
- Random seed: 42
- Hold-out proportion: 20%
- Stratification verified: True
- Overlapping indices: 0
- Cross-validation folds: 5
- Model selection metric: F1-score

### Approved Model Features

age, sibsp, parch, fare, pclass, sex, embarked

### Dataset Fingerprint

`81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2`

## 4. Exploratory Data Analysis

Exploratory data analysis is performed on training data only. The analysis examines class distribution, missing values, numerical features, and relationships between features and passenger survival.

The hold-out dataset is not used for exploratory analysis.

![Class distribution](../figures/class_distribution.png)

![Missing values](../figures/missing_values.png)

![Correlation matrix](../figures/correlation_matrix.png)

![Survival by passenger class](../figures/survival_by_class.png)

![Survival by sex](../figures/survival_by_sex.png)

## 5. Preprocessing and Methodology

The dataset is divided using a stratified train-test split. Exploratory data analysis, preprocessing, cross-validation, and model selection are restricted to training data.

Numerical features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding.

Preprocessing is integrated into machine learning pipelines to prevent information from validation folds leaking into training.

The candidate model with the highest training cross-validation F1-score is selected before final hold-out evaluation.

## 6. Training Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| dummy_baseline | 0.6166 ± 0.0027 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 |
| logistic_regression | 0.8020 ± 0.0142 | 0.7652 ± 0.0271 | 0.6997 ± 0.0368 | 0.7301 ± 0.0217 | 0.8532 ± 0.0218 |
| random_forest | 0.8132 ± 0.0298 | 0.8096 ± 0.0701 | 0.6776 ± 0.0383 | 0.7360 ± 0.0386 | 0.8746 ± 0.0201 |

The table reports mean scores and standard deviations across the cross-validation folds.

![Cross-validation comparison](../figures/cross_validation_comparison.png)

## 7. Model Selection

Selected model: **random_forest**

Model selection is based on training cross-validation F1-score rather than hold-out performance.

## 8. Leakage Prevention and Validation

- Validation verdict: GO
- Passed checks: 19/19

| Validation Check | Result |
|---|---|
| Approved Features | PASS |
| No Split Overlap | PASS |
| Split Configuration | PASS |
| Training Alignment | PASS |
| Stratified Cv Folds | PASS |
| Pipeline Integrity | PASS |
| Unfitted Original Preprocessor | PASS |
| Baseline Included | PASS |
| All Metrics Reported | PASS |
| Model Selection Integrity | PASS |
| Final Models Fitted | PASS |
| Holdout Isolation | PASS |
| Training Only Eda | PASS |
| Reject Alive | PASS |
| Reject Boat | PASS |
| Reject Body | PASS |
| Reject Survived | PASS |
| Reject Unknown Feature | PASS |
| Reject Duplicate Feature | PASS |

The system excludes forbidden features, checks split overlap, verifies stratification, and protects the hold-out dataset.

Forbidden input features include survived, alive, boat, and body.

The target variable is used only as the classification label.

## 9. Final Hold-out Evaluation

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| dummy_baseline | 0.6145 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| random_forest | 0.7877 | 0.7925 | 0.6087 | 0.6885 | 0.8377 |

- Hold-out rows: 179
- Model selection changed: False
- Models refitted on hold-out: False

The selected model and baseline are evaluated using the protected hold-out dataset after validation approval.

![Hold-out model comparison](../figures/holdout_model_comparison.png)

![ROC curves](../figures/roc_curves.png)

### Confusion Matrices

#### dummy_baseline

| Actual / Predicted | Not Survived | Survived |
|---|---:|---:|
| Not Survived | 110 | 0 |
| Survived | 69 | 0 |

![dummy_baseline confusion matrix](../figures/dummy_baseline_confusion_matrix.png)

#### random_forest

| Actual / Predicted | Not Survived | Survived |
|---|---:|---:|
| Not Survived | 99 | 11 |
| Survived | 27 | 42 |

![random_forest confusion matrix](../figures/random_forest_confusion_matrix.png)

## 10. Agent Decisions

The original in-memory agent decisions were unavailable during reporting recovery. Recovery decisions are recorded separately from the original experiment.

## 11. Conclusion

The selected model was random_forest. Hold-out accuracy was 0.7877, precision was 0.7925, recall was 0.6087, F1-score was 0.6885, and ROC-AUC was 0.8377. The selected model exceeded the baseline in hold-out F1-score. The F1 difference was +0.6885. These results do not guarantee generalization to other populations.

## 12. Limitations

- The Titanic dataset represents a historical event.
- Some passenger information is missing.
- Passenger observations may not be independent.
- Results may not generalize to other populations.
- Automated checks cannot guarantee the absence of every possible form of leakage.
- LLM decisions may contain interpretation errors.
- Agents review and coordinate controlled Python operations rather than independently generating all machine learning code.

## 13. Reproducibility

The project records dataset fingerprints, split indices, model selection results, evaluation metrics, validation checks, and environment information.

The hold-out evaluation lock prevents repeated evaluation through the standard workflow.

### Generated Artifacts

- Dataset summary
- Dataset split indices
- Exploratory data analysis figures
- Descriptive statistics
- Preprocessing summary
- Cross-validation results
- Model selection results
- Validation report
- Trained machine learning models
- Hold-out evaluation results
- Confusion matrices and ROC curves
- Environment information
- Final project report

## 14. Reporting Recovery

The original workflow completed model evaluation but encountered a Python error during report generation.

The error was caused by unfinished placeholders in the Reporting Agent.

This report was recovered from existing saved artifacts. No models were retrained and no hold-out predictions were repeated.

The original in-memory agent decisions and execution logs were unavailable during recovery.

The original failure log and hold-out evaluation lock have been preserved.

Environment information was collected during reporting recovery.