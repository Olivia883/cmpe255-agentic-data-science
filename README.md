# CMPE 255 - Agentic Data Science System

## Project Information

| Information | Details |
|---|---|
| Assignment | Midterm Project |
| Semester | Fall 2026 |
| Author | Olivia Hunter |
| Dataset | Titanic |
| Programming Language | Python |
| Language Model | Qwen 2.5 7B (Ollama) |
| Problem Type | Binary Classification |

## Project Overview

This project implements an AI-assisted multi-agent data science system using the Titanic dataset to predict passenger survival.

The system contains eight specialized agents guided by reusable SKILL.md files. LangGraph coordinates the agents, while LangChain and Ollama provide local AI integration.

The project focuses on preventing data leakage, reducing reward hacking risks, comparing machine learning models, and performing honest hold-out evaluation.

## Project Demonstration

[Watch the Project Demonstration on YouTube](https://youtu.be/NPQrl5iXgX0)

**Video Duration:** 8 minutes and 11 seconds

[View the Final Experiment Report](artifacts/reports/final_report.md)

## Table Of Contents

- [Project Objectives](#project-objectives)
- [Technologies Used](#technologies-used)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Agent Skills](#agent-skills)
- [Dataset](#dataset)
- [Data Science Workflow](#data-science-workflow)
- [Reward Hacking Prevention](#reward-hacking-prevention)
- [Experimental Results](#experimental-results)
- [Project Setup](#project-setup)
- [Generated Artifacts](#generated-artifacts)
- [Project Limitations](#project-limitations)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)

## Project Objectives

- Develop a multi-agent data science system.
- Create reusable SKILL.md files for specialized agents.
- Implement an end-to-end data science workflow.
- Analyze and preprocess the Titanic dataset.
- Train and compare multiple machine learning models.
- Use stratified splitting and machine learning pipelines.
- Prevent data leakage and reduce reward hacking risks.
- Compare models using a baseline and multiple evaluation metrics.
- Perform honest hold-out evaluation.
- Generate reports and visualizations.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib and Seaborn | Data visualization |
| LangGraph | Multi-agent workflow coordination |
| LangChain and LangChain-Ollama | AI integration |
| Ollama | Local language model execution |
| Qwen 2.5 7B | AI-assisted agent decisions |
| Python-dotenv | Environment configuration |
| Joblib | Saving trained models |
| Pytest | Automated testing |
| Git and GitHub | Version control |

## System Architecture

The system uses eight specialized agents coordinated through LangGraph.

```mermaid
flowchart TD
    A[Main Application] --> B[Supervisor Agent]
    B --> C[Data Loading Agent]
    C --> D[EDA Agent]
    D --> E[Preprocessing Agent]
    E --> F[Modeling Agent]
    F --> G[Validation Agent]
    G --> H{Validation Passed?}
    H -->|Yes| I[Evaluation Agent]
    H -->|No| J[Reporting Agent]
    I --> J
    J --> K[Generated Artifacts]
```

### Agent Responsibilities

| Agent | Responsibility |
|---|---|
| Supervisor | Coordinates the workflow |
| Data Loading | Loads, validates, and splits the dataset |
| EDA | Analyzes training data and generates visualizations |
| Preprocessing | Handles missing values, scaling, and encoding |
| Modeling | Trains, compares, and selects models |
| Validation | Checks for leakage and evaluation violations |
| Evaluation | Performs final hold-out evaluation |
| Reporting | Generates reports and summaries |

Each agent uses its assigned SKILL.md file to review its task. The local language model provides decisions, while Python performs the actual data processing, training, and evaluation.

The language model cannot override failed programmatic validation checks.

## Project Structure

```text
cmpe255-agentic-data-science/
├── agents/
│   ├── __init__.py
│   ├── supervisor_agent.py
│   ├── data_loader_agent.py
│   ├── eda_agent.py
│   ├── preprocessing_agent.py
│   ├── modeling_agent.py
│   ├── validation_agent.py
│   ├── evaluation_agent.py
│   └── reporting_agent.py
├── artifacts/
│   ├── figures/
│   ├── models/
│   ├── reports/
│   └── logs/
├── data/
│   └── README.md
├── skills/
│   ├── supervisor/
│   ├── data-loading/
│   ├── exploratory-data-analysis/
│   ├── preprocessing/
│   ├── model-training/
│   ├── leakage-detection/
│   ├── model-evaluation/
│   └── reporting/
├── tests/
│   ├── test_leakage.py
│   ├── test_pipeline.py
│   └── test_split.py
├── utils/
│   ├── __init__.py
│   ├── skill_loader.py
│   └── metrics.py
├── .env.example
├── .gitignore
├── config.py
├── main.py
├── recover_report.py
├── requirements.txt
├── requirements-lock.txt
├── workflow.py
└── README.md
```

## Agent Skills

Each agent has a reusable SKILL.md file containing instructions, responsibilities, and rules.

| Skill | Purpose |
|---|---|
| [Supervisor](skills/supervisor/SKILL.md) | Manage workflow execution |
| [Data Loading](skills/data-loading/SKILL.md) | Load and split the dataset |
| [Exploratory Data Analysis](skills/exploratory-data-analysis/SKILL.md) | Analyze training data |
| [Preprocessing](skills/preprocessing/SKILL.md) | Prepare model inputs |
| [Model Training](skills/model-training/SKILL.md) | Train and compare models |
| [Leakage Detection](skills/leakage-detection/SKILL.md) | Detect data leakage risks |
| [Model Evaluation](skills/model-evaluation/SKILL.md) | Perform honest evaluation |
| [Reporting](skills/reporting/SKILL.md) | Document experiment results |

The agent implementations and skills were developed for this academic project with AI assistance.

Agents review their assigned tasks and return one of three decisions:

- **GO:** Continue with the task.
- **FIX-FIRST:** Correct the identified issue before continuing.
- **STOP:** Block the task.

## Dataset

The project uses the Titanic dataset from the Seaborn dataset repository to predict whether a passenger survived.

| Information | Value |
|---|---|
| Total rows | 891 |
| Total columns | 15 |
| Training rows | 712 (80%) |
| Hold-out rows | 179 (20%) |
| Target variable | survived |
| Random seed | 42 |
| Stratified split | Yes |

### Approved Features

| Feature | Type | Description |
|---|---|---|
| age | Numerical | Passenger age |
| sibsp | Numerical | Siblings and spouses aboard |
| parch | Numerical | Parents and children aboard |
| fare | Numerical | Passenger fare |
| pclass | Categorical | Passenger ticket class |
| sex | Categorical | Passenger sex |
| embarked | Categorical | Port of embarkation |

Target Variable Represents Passenger Survival:

- `0`: Did Not Survive
- `1`: Survived

The columns `survived`, `alive`, `boat`, and `body` are prohibited as model inputs to prevent target leakage.

**Dataset Source:** [Titanic Dataset](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)

The raw dataset is stored locally and is not included in the repository.

See [Dataset Documentation](data/README.md) for additional information.

## Data Science Workflow

The System Follows These Steps:

1. Load and validate the Titanic dataset.
2. Create an 80/20 stratified training and hold-out split.
3. Perform exploratory data analysis using training data.
4. Create preprocessing and classification pipelines.
5. Train and compare three classification models.
6. Perform five-fold stratified cross-validation.
7. Select the best candidate using mean F1-score.
8. Perform validation and leakage checks.
9. Evaluate the selected model and baseline on hold-out data.
10. Generate reports, figures, and model artifacts.

### Data Preprocessing

Numerical features use median imputation and standard scaling. Categorical features use most frequent imputation and one-hot encoding.

All learned preprocessing operations are fitted inside scikit-learn pipelines using training data.

### Machine Learning Models

| Model | Purpose |
|---|---|
| DummyClassifier | Majority-class baseline |
| Logistic Regression | Classification model |
| Random Forest | Classification model using multiple decision trees |

Random Forest was selected because it achieved the highest mean cross-validation F1-score among the candidate models.

## Reward Hacking Prevention

The following safeguards are implemented to reduce data leakage and reward hacking risks:

- **Feature selection:** Only approved features are used as model inputs.
- **Stratified splitting:** Training and hold-out data are separated before training.
- **Training-only analysis:** Hold-out data is not used during exploratory analysis.
- **Machine learning pipelines:** Preprocessing is fitted within each training fold.
- **Baseline comparison:** A DummyClassifier provides a performance reference.
- **Multiple metrics:** Models are evaluated using accuracy, precision, recall, F1-score, and ROC-AUC.
- **Fixed model selection:** The best candidate is selected using training-only cross-validation F1-score.
- **Validation checks:** Final evaluation is blocked if validation fails.
- **Honest hold-out evaluation:** Hold-out data is not used for model selection or retraining.
- **Evaluation lock:** Helps prevent accidental repeated hold-out evaluation.

## Experimental Results

### Cross-Validation Results

Five-fold stratified cross-validation was performed using the 712 training rows.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.6166 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.8020 | 0.7652 | 0.6997 | 0.7301 | 0.8532 |
| Random Forest | 0.8132 | 0.8096 | 0.6776 | 0.7360 | 0.8746 |

**Selected Model:** Random Forest

![Cross-Validation Comparison](artifacts/figures/cross_validation_comparison.png)

### Hold-out Evaluation

The baseline and selected model were evaluated using the 179 reserved hold-out rows.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.6145 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Random Forest | 0.7877 | 0.7925 | 0.6087 | 0.6885 | 0.8377 |

Random Forest achieved a hold-out accuracy of **78.77%**, improving upon the baseline by approximately 17.32 percentage points.

![Hold-out Model Comparison](artifacts/figures/holdout_model_comparison.png)

### Confusion Matrix

![Random Forest Confusion Matrix](artifacts/figures/random_forest_confusion_matrix.png)

Random Forest correctly classified 141 of the 179 hold-out observations. However, it failed to identify 27 actual survivors.

### Validation & Testing

| Measurement | Result |
|---|---|
| Programmatic validation checks | 13/13 passed |
| Leakage detection probes | 6/6 passed |
| Total validation checks | 19/19 passed |
| Automated tests | 66/66 passed |
| Validation verdict | GO |

The automated tests cover dataset splitting, preprocessing pipelines, model selection, and data leakage prevention.

Detailed Results:

- [Final Experiment Report](artifacts/reports/final_report.md)
- [Cross-Validation Results](artifacts/reports/cross_validation_results.csv)
- [Hold-out Results](artifacts/reports/holdout_metrics.csv)
- [Validation Report](artifacts/reports/validation_report.json)
- [Automated Test Results](artifacts/reports/test_results.xml)

## Project Setup

### Requirements

- Python 3.11 recommended
- Git
- Ollama
- Qwen 2.5 7B language model

### Installation

Clone The Repository:

```bash
git clone https://github.com/Olivia883/cmpe255-agentic-data-science.git
cd cmpe255-agentic-data-science
```

Create & Activate A Virtual Environment On macOS Or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install The Required Python Packages:

```bash
python -m pip install -r requirements.txt
```

Install [Ollama](https://ollama.com/download) and download the language model:

```bash
ollama pull qwen2.5:7b
```

Start Ollama If it's not Already Running:

```bash
ollama serve
```

Create A Local Environment Configuration With Activated Environment In Terminal:

```bash
cp .env.example .env
```

Download The Titanic Dataset:

```bash
mkdir -p data
curl -fL https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv -o data/titanic.csv
```

The project uses local AI inference and does not require a paid external API key.

The `requirements-lock.txt` file records the installed development environment, while `requirements.txt` contains the primary project dependencies.

### Automated Tests

```bash
python -m pytest tests/ -q
```

Recorded Result:

```text
66 passed
```

### Running The Workflow

The Main Workflow Entry Point Is:

```bash
python main.py
```

**Note:** The submitted experiment has already completed hold-out evaluation. The included evaluation lock intentionally prevents another official run.

To review the completed experiment, see the saved artifacts and final report. Any independent reproduction should use a separate working copy with fresh experiment artifacts while preserving the original submitted results and evaluation lock.

## Generated Artifacts

The project includes 37 generated artifact files.

| Category | Files | Location |
|---|---:|---|
| Figures | 14 | [Figures](artifacts/figures/) |
| Trained models | 2 | [Models](artifacts/models/) |
| Reports and evaluation lock | 17 | [Reports](artifacts/reports/) |
| Logs | 4 | [Logs](artifacts/logs/) |
| **Total** | **37** | [Artifacts](artifacts/) |

These artifacts include visualizations, trained model pipelines, evaluation metrics, validation results, experiment configurations, and available execution logs.

## Project Limitations

- The Titanic dataset is relatively small and contains missing values.
- The models may not generalize to unrelated datasets.
- Related passengers may appear in different dataset splits.
- Random Forest does not correctly identify every survivor.
- Language model responses may vary between executions.
- Validation checks reduce leakage risks but cannot guarantee that every possible form of leakage is absent.
- The evaluation lock prevents accidental repeated evaluation but is not a complete security boundary.

The original workflow completed training, validation, and hold-out evaluation but encountered an error during report generation.

The reporting code was corrected, and the final report was recovered using [recover_report.py](recover_report.py) without retraining models, changing model selection, or repeating hold-out evaluation.

The original complete agent execution logs were not preserved. The recovery logs and environment information are identified separately in the experiment artifacts.

## Future Improvements

- Support additional datasets, such as Adult Income.
- Add more machine learning models.
- Support regression and clustering tasks.
- Implement group-based dataset splitting.
- Improve automated leakage detection.
- Expand automated testing.
- Support additional local language models.
- Save agent decisions and execution logs throughout the workflow.
- Improve error handling and experiment tracking.
- Create an interactive data science dashboard.

## Conclusion

This project demonstrates how AI-assisted agents and reusable SKILL.md files can work together to perform a data science experiment.

The system uses stratified splitting, machine learning pipelines, baseline comparison, multiple evaluation metrics, and validation checks to reduce data leakage and reward hacking risks.

Random Forest achieved a final hold-out accuracy of 78.77% and an F1-score of 0.6885. All 19 validation checks and 66 automated tests passed.

The project provides a reusable foundation for future AI-assisted data science applications.
