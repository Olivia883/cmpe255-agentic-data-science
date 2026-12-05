---
name: reporting
description: Generate accurate and reproducible data science reports using recorded experiment results.
version: "1.0"
---

# Reporting Skill

<!-- Explain what the experiment actually achieved. -->

## Objective

Generate a complete data science project report
using recorded results from the multi-agent workflow.

The report must explain the methodology,
model performance, validation checks,
limitations, and conclusions.

## Step 1: Project Overview

Include:

- Course: CMPE 255 Data Mining
- Project title
- Project objective
- Dataset name
- Classification task
- Workflow execution status
- Execution mode
- Run ID

Distinguish LLM-assisted execution from
deterministic execution.

## Step 2: Dataset Description

<!-- Explain the data used in the experiment. -->

Include:

- Dataset source
- Dataset fingerprint
- Number of records
- Approved features
- Target variable
- Training dataset size
- Hold-out dataset size
- Missing values
- Class distribution when available

## Step 3: Multi-Agent Architecture

Explain Responsibilities Of:

1. Supervisor Agent
2. Data Loading Agent
3. EDA Agent
4. Preprocessing Agent
5. Modeling Agent
6. Validation Agent
7. Evaluation Agent
8. Reporting Agent

Explain how SKILL.md instructions guide
the agents during execution.

Describe the actual level of LLM involvement.

Do not claim that the LLM autonomously generates
or executes model code when it only reviews tasks.

## Step 4: Methodology

Document:

- Stratified train-test split
- Fixed random seed
- Training-only exploratory analysis
- Numerical imputation
- Categorical imputation
- Numerical scaling
- One-hot encoding
- Model pipelines
- Stratified cross-validation
- Baseline model
- Candidate models
- Model selection criteria

## Step 5: Exploratory Data Analysis

<!-- Include useful findings from training data. -->

Report Available:

- Missing value summaries
- Class distributions
- Descriptive statistics
- Numerical distributions
- Categorical relationships
- Correlation analysis

Reference the generated visualizations.

Do not claim causation from observed relationships.

## Step 6: Cross-Validation Results

Report Results For:

- DummyClassifier
- Logistic Regression
- Random Forest

Include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Report mean scores and standard deviations.

Explain which candidate was selected using
the predefined F1-score criterion.

Do not hide models with lower scores.

## Step 7: Validation Results

<!-- Show evidence of leakage prevention. -->

Report:

- Validation verdict
- Individual validation checks
- Leakage probe results
- Number of passed checks
- Number of total checks
- Failed checks, if any

Explain How The System Reduces The Risk Of:

- Target leakage
- Preprocessing leakage
- Invalid model selection
- Hold-out contamination
- Reward hacking

Do not describe a failed audit as successful.

## Step 8: Final Hold-out Results

If evaluation was completed, report:

- Baseline performance
- Selected model performance
- All five required metrics
- Confusion matrices
- ROC curves
- Model comparison

If evaluation was blocked, clearly state
that final hold-out results are unavailable.

Never invent missing metrics.

## Step 9: Discuss Limitations

Include Relevant Limitations:

- Small historical dataset
- Missing passenger information
- Possible class imbalance
- Possible relationships between passengers
- Limited generalization to other datasets
- Row-level rather than group-level splitting
- Limitations of programmatic leakage checks
- Limited LLM autonomy

Do not claim that the system eliminates
every possible form of data leakage.

## Step 10: Generate the Conclusion

<!-- Summarize the measured results honestly. -->

Explain:

- Which candidate was selected
- How the selected model performed
- How it compared with the baseline
- Whether validation passed
- Whether hold-out evaluation was completed

If the model performs worse than the baseline,
include that finding.

Avoid unsupported claims about model quality.

## Step 11: Reproducibility

Record:

- Python version
- Operating system
- Package versions
- Random seed
- Dataset fingerprint
- Agent decisions
- Agent execution logs
- Skill fingerprints

Do not include API keys, passwords,
or other private credentials.

## Step 12: References

Include Relevant Project references:

- Seaborn Titanic dataset
- Scikit-learn documentation
- LangGraph
- AI Data Science Team
- Data Science Agent Skills

Clearly distinguish external references
from original project implementation.

## Generated Artifacts

- artifacts/reports/final_report.md
- artifacts/reports/environment.json
- artifacts/reports/project_summary.json
- artifacts/logs/agent_execution_log.json
- artifacts/logs/agent_decisions.json
- artifacts/figures/cross_validation_comparison.png

## Safety Rules

<!-- Reports must reflect actual results. -->

- Never fabricate results.
- Never hide failed validation checks.
- Never report only favorable metrics.
- Never claim that an unfinished experiment succeeded.
- Never expose private credentials.
- Never change recorded evaluation results.
- Never use hold-out results for further tuning.
- Never overstate the system's capabilities.

## Approval Criteria

Return GO when the proposed report will
accurately describe the recorded experiment.

Return FIX-FIRST when required reporting
information is missing or inconsistent.

Return STOP when the proposed report includes
fabricated results or misleading claims.

A failed experiment may still receive GO for
honest reporting of its failure.

## Response Format

Return Only A JSON Object:

{
    "verdict": "GO",
    "reason": "The proposed report accurately documents the experiment and its available results."
}