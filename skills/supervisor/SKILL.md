---
name: supervisor
description: Coordinate the data science workflow and enforce safe evaluation practices.
version: "1.0"
---

# Supervisor Skill

<!-- Controls the complete multi-agent workflow. -->

## Objective

Manage an end-to-end data science workflow for binary
classification using the Titanic dataset.

Ensure that each agent completes its assigned task
without introducing data leakage or reward hacking.

## Workflow Order

<!-- Run the agents in the correct order. -->

1. Data Loading Agent
2. Exploratory Data Analysis Agent
3. Preprocessing Agent
4. Modeling Agent
5. Validation Agent
6. Evaluation Agent
7. Reporting Agent

## Project Configuration

- Dataset: Titanic
- Target Variable: Survived
- Training Size: 80%
- Hold-out Size: 20%
- Random Seed: 42
- Cross-Validation Folds: 5
- Model Selection Metric: F1-score
- Classification Type: Binary Classification

## Approved Features

<!-- Only use information available before the outcome. -->

Numerical Features:

- age
- sibsp
- parch
- fare

Categorical Features:

- pclass
- sex
- embarked

## Forbidden Features

- survived
- alive
- boat
- body

The target variable may be used as a label but never
as an input feature.

## Instructions

1. Review the proposed workflow configuration.
2. Require a stratified train-test split.
3. Require training-only exploratory analysis.
4. Require preprocessing inside scikit-learn pipelines.
5. Require a baseline model.
6. Require stratified cross-validation.
7. Require multiple evaluation metrics.
8. Require validation before hold-out evaluation.
9. Require honest reporting of all results.

## Required Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Safety Rules

<!-- Prevent unfair improvements in model scores. -->

- Never change the random seed to improve performance.
- Never allow hold-out data during model development.
- Never select models using hold-out results.
- Never skip failed validation checks.
- Never fabricate or hide results.
- Never modify the evaluation protocol after testing.
- Never override programmatic safety checks.

## Expected Outputs

- Approved workflow configuration
- Evaluation protocol
- Workflow diagram
- Agent execution logs
- Agent decision logs

## Approval Criteria

Return GO when the proposed configuration follows
the required evaluation protocol.

Return FIX-FIRST when a required configuration
detail is missing or incorrect.

Return STOP when the proposed workflow introduces
leakage or dishonest evaluation practices.

Review only the supplied context. Do not claim that
future steps have already been completed.

## Response Format

<!-- The Python agent expects a JSON response. -->

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "The proposed workflow follows the required evaluation protocol."
}