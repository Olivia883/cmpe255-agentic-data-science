# CMPE 255 - Agentic Data Science System

## Project Information

| Information | Details |
|---|---|
| University | San José State University |
| Course | CMPE 255 - Data Mining |
| Assignment | Midterm Project |
| Semester | Fall 2026 |
| Author | Olivia Hunter |
| Dataset | Titanic |
| Programming Language | Python |
| Problem Type | Binary Classification |
| LLM Provider | Ollama |
| Language Model | Qwen 2.5 7B |
| Experiment Status | Evaluation completed; reporting recovered |

## Project Overview

This project implements an AI-assisted multi-agent data science system that performs a complete machine learning experiment using the Titanic dataset.

The system uses eight specialized agents guided by reusable SKILL.md files to perform data loading, exploratory data analysis, preprocessing, model training, validation, evaluation, and reporting.

LangGraph coordinates the agents, while LangChain and Ollama provide local language model integration.

The language model reviews proposed tasks and provides structured decisions. Python and scikit-learn perform the actual data science operations and programmatic validation checks.

The project focuses on responsible machine learning practices, including preventing data leakage, reducing reward hacking risks, maintaining reproducibility, and performing honest hold-out evaluation.

The original experiment completed model training, validation, and hold-out evaluation. A reporting-stage error was subsequently corrected, and the final report was recovered without retraining models or repeating hold-out evaluation.

## Results at a Glance

| Measurement | Result |
|---|---|
| Total dataset rows | 891 |
| Training rows | 712 |
| Hold-out rows | 179 |
| Specialized agents | 8 |
| Reusable SKILL.md files | 8 |
| Models compared | 3 |
| Cross-validation folds | 5 |
| Selected model | Random Forest |
| Mean cross-validation F1-score | 0.7360 |
| Hold-out accuracy | 78.77% |
| Hold-out precision | 79.25% |
| Hold-out recall | 60.87% |
| Hold-out F1-score | 0.6885 |
| Hold-out ROC-AUC | 0.8377 |
| Validation checks and probes | 19/19 passed |
| Automated tests | 66/66 passed |

The complete experiment report is available here:

[Final Experiment Report](artifacts/reports/final_report.md)

## Table of Contents

- [Project Objectives](#project-objectives)
- [Technologies Used](#technologies-used)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Multi-Agent System](#multi-agent-system)
- [Agent Skills](#agent-skills)
- [Agent Decision System](#agent-decision-system)
- [Dataset](#dataset)
- [Data Science Workflow](#data-science-workflow)
- [Machine Learning Models](#machine-learning-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Reward Hacking Prevention](#reward-hacking-prevention)
- [Validation Checks](#validation-checks)
- [Experimental Results](#experimental-results)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Automated Testing](#automated-testing)
- [Generated Artifacts](#generated-artifacts)
- [Reporting Recovery](#reporting-recovery)
- [Reproducibility](#reproducibility)
- [Security and Privacy](#security-and-privacy)
- [Project Limitations](#project-limitations)
- [Future Improvements](#future-improvements)
- [Project Demonstration](#project-demonstration)
- [References](#references)
- [Conclusion](#conclusion)

## Project Objectives

The main objectives of this project are:

- Develop a multi-agent data science system.
- Create reusable SKILL.md instructions for each agent.
- Implement an end-to-end data science workflow.
- Analyze and preprocess the Titanic dataset.
- Train and compare multiple classification models.
- Establish a baseline model.
- Use stratified dataset splitting.
- Use scikit-learn pipelines.
- Perform stratified cross-validation.
- Prevent common forms of data leakage.
- Reduce reward hacking risks.
- Evaluate models using multiple performance metrics.
- Perform honest hold-out evaluation.
- Generate reproducible reports and visualizations.
- Integrate a locally hosted language model.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and data manipulation |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning and evaluation |
| Seaborn | Statistical visualization |
| Matplotlib | Data visualization |
| LangGraph | Multi-agent workflow coordination |
| LangChain | Language model integration |
| LangChain-Ollama | Local language model integration |
| Ollama | Local language model inference |
| Qwen 2.5 7B | AI-assisted agent decisions |
| Python-dotenv | Environment configuration |
| Joblib | Saving trained model pipelines |
| Pytest | Automated testing |
| Git and GitHub | Version control and project submission |

## System Architecture

The system contains eight specialized agents coordinated through a LangGraph workflow.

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

Each agent loads its assigned SKILL.md file.

The language model reviews the assigned task using the skill instructions and returns a structured decision.

Python performs the actual data processing, model training, evaluation, and validation.

The language model cannot override failed programmatic validation checks.

### AI-Assisted Agent Architecture

```mermaid
flowchart TD
    A[Assigned Agent Task] --> B[Load SKILL.md]
    B --> C[Prepare Task Context]
    C --> D[Local Ollama Language Model]
    D --> E{Agent Decision}
    E -->|GO| F[Execute Python Operations]
    E -->|FIX-FIRST| G[Block Task]
    E -->|STOP| G
    F --> H[Programmatic Validation]
    H --> I[Workflow State and Artifacts]
```

This design separates language model reasoning from controlled machine learning operations.

## Project Structure

```text
cmpe255-agentic-data-science/
│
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
│
├── artifacts/
│   ├── figures/
│   ├── models/
│   ├── reports/
│   └── logs/
│
├── data/
│   └── README.md
│
├── skills/
│   ├── supervisor/
│   │   └── SKILL.md
│   ├── data-loading/
│   │   └── SKILL.md
│   ├── exploratory-data-analysis/
│   │   └── SKILL.md
│   ├── preprocessing/
│   │   └── SKILL.md
│   ├── model-training/
│   │   └── SKILL.md
│   ├── leakage-detection/
│   │   └── SKILL.md
│   ├── model-evaluation/
│   │   └── SKILL.md
│   └── reporting/
│       └── SKILL.md
│
├── tests/
│   ├── test_leakage.py
│   ├── test_pipeline.py
│   └── test_split.py
│
├── utils/
│   ├── __init__.py
│   ├── skill_loader.py
│   └── metrics.py
│
├── .env.example
├── .gitignore
├── config.py
├── main.py
├── recover_report.py
├── README.md
├── requirements.txt
├── requirements-lock.txt
└── workflow.py
```

The local dataset file, private environment configuration, virtual environment, and IDE configuration are excluded from version control.

## Multi-Agent System

### 1. Supervisor Agent

Coordinates the complete data science workflow.

Implementation:

[supervisor_agent.py](agents/supervisor_agent.py)

Responsibilities:

- Initialize the workflow.
- Coordinate specialized agents.
- Enforce the evaluation protocol.
- Control workflow execution.
- Maintain workflow state.
- Record agent decisions during execution.
- Block evaluation when validation fails.

### 2. Data Loading Agent

Loads and prepares the Titanic dataset.

Implementation:

[data_loader_agent.py](agents/data_loader_agent.py)

Responsibilities:

- Load the local Titanic CSV file.
- Validate dataset columns.
- Select approved features.
- Check target labels.
- Perform a stratified train-test split.
- Protect the reserved hold-out dataset.
- Verify dataset separation.
- Record the dataset fingerprint.

### 3. Exploratory Data Analysis Agent

Analyzes the training dataset.

Implementation:

[eda_agent.py](agents/eda_agent.py)

Responsibilities:

- Analyze missing values.
- Examine class distribution.
- Calculate descriptive statistics.
- Analyze numerical features.
- Examine categorical relationships.
- Generate visualizations.
- Perform correlation analysis.
- Identify possible duplicate feature rows.

The hold-out dataset is not used during exploratory data analysis.

### 4. Preprocessing Agent

Creates leakage-safe preprocessing pipelines.

Implementation:

[preprocessing_agent.py](agents/preprocessing_agent.py)

Responsibilities:

- Validate approved features.
- Handle missing numerical values.
- Handle missing categorical values.
- Scale numerical features.
- Encode categorical features.
- Create an unfitted ColumnTransformer.
- Ensure learned transformations are performed inside pipelines.

### 5. Modeling Agent

Trains and compares classification models.

Implementation:

[modeling_agent.py](agents/modeling_agent.py)

Responsibilities:

- Create a baseline model.
- Create candidate machine learning models.
- Build complete model pipelines.
- Perform stratified cross-validation.
- Calculate multiple evaluation metrics.
- Select the final candidate using F1-score.
- Fit the baseline and selected model using training data.

### 6. Validation Agent

Checks the workflow for data leakage and reward hacking risks.

Implementation:

[validation_agent.py](agents/validation_agent.py)

Responsibilities:

- Validate approved features.
- Detect forbidden features.
- Check dataset separation.
- Verify preprocessing pipelines.
- Verify stratified cross-validation.
- Verify baseline inclusion.
- Verify model selection.
- Perform intentional leakage probes.
- Approve or reject final evaluation.

### 7. Evaluation Agent

Performs final hold-out evaluation.

Implementation:

[evaluation_agent.py](agents/evaluation_agent.py)

Responsibilities:

- Confirm validation approval.
- Protect the selected model.
- Create the hold-out evaluation lock.
- Release the reserved hold-out dataset.
- Generate predictions.
- Calculate final evaluation metrics.
- Generate confusion matrices.
- Generate ROC curves.
- Compare the baseline and selected model.

The evaluation agent does not retrain models or change model selection using hold-out results.

### 8. Reporting Agent

Generates project documentation and experiment results.

Implementation:

[reporting_agent.py](agents/reporting_agent.py)

Responsibilities:

- Summarize dataset information.
- Document the methodology.
- Report cross-validation results.
- Report validation checks.
- Report final hold-out results.
- Explain project limitations.
- Save available execution logs and agent decisions.
- Record environment information.
- Generate the final report.
- Support transparent reporting recovery.

## Agent Skills

Each agent uses a dedicated SKILL.md file containing instructions, responsibilities, safety rules, and approval criteria.

| Skill | Purpose |
|---|---|
| [Supervisor](skills/supervisor/SKILL.md) | Coordinate workflow execution |
| [Data Loading](skills/data-loading/SKILL.md) | Load, validate, and split data |
| [Exploratory Data Analysis](skills/exploratory-data-analysis/SKILL.md) | Analyze training data |
| [Preprocessing](skills/preprocessing/SKILL.md) | Create safe preprocessing pipelines |
| [Model Training](skills/model-training/SKILL.md) | Train and compare models |
| [Leakage Detection](skills/leakage-detection/SKILL.md) | Detect leakage and reward hacking risks |
| [Model Evaluation](skills/model-evaluation/SKILL.md) | Perform honest hold-out evaluation |
| [Reporting](skills/reporting/SKILL.md) | Document experiment results |

The skills were developed for this academic project with AI assistance.

The system records SHA-256 fingerprints of the skill files to help track changes to agent instructions.

The recorded skill manifest is available in:

[skill_manifest.json](artifacts/logs/skill_manifest.json)

## Agent Decision System

Each AI-assisted agent reviews its assigned task and returns a structured decision.

| Decision | Meaning |
|---|---|
| GO | The task follows the required protocol |
| FIX-FIRST | Information or configuration needs correction |
| STOP | The task violates a safety requirement |

Example agent response:

```json
{
    "verdict": "GO",
    "reason": "The proposed task follows the evaluation protocol."
}
```

The workflow blocks tasks that receive FIX-FIRST or STOP.

Language model decisions cannot override failed programmatic validation checks.

### Local Language Model

The project uses the Qwen 2.5 7B language model through Ollama.

| Configuration | Value |
|---|---|
| Provider | Ollama |
| Model | qwen2.5:7b |
| Server | http://localhost:11434 |
| Temperature | 0 |
| Response format | JSON |
| Inference | Local |

Local inference avoids the need for paid external language model API requests.

Internet access is required for initial software, dependency, model, and dataset downloads. Once the required resources are installed locally, the experiment can operate using the local dataset and language model.

## Dataset

The project uses the Titanic dataset from the Seaborn public dataset repository.

The objective is to predict passenger survival.

### Dataset Information

| Information | Value |
|---|---|
| Dataset | Titanic |
| Total rows | 891 |
| Total columns | 15 |
| Training rows | 712 |
| Hold-out rows | 179 |
| Target variable | survived |
| Problem type | Binary classification |
| Dataset loading | Local CSV |
| Local dataset path | data/titanic.csv |

### Classification Labels

- 0: Passenger did not survive.
- 1: Passenger survived.

### Approved Features

| Feature | Type | Description |
|---|---|---|
| age | Numerical | Passenger age |
| sibsp | Numerical | Number of siblings and spouses aboard |
| parch | Numerical | Number of parents and children aboard |
| fare | Numerical | Passenger fare |
| pclass | Categorical | Passenger ticket class |
| sex | Categorical | Passenger sex |
| embarked | Categorical | Port of embarkation |

### Forbidden Features

The following features are prohibited as model inputs:

- survived
- alive
- boat
- body

The target variable is used only as the classification label.

An explicit feature whitelist prevents unapproved columns from entering the model pipelines.

### Dataset Source

https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

The raw CSV is not included in the repository.

Additional dataset information and download instructions are available in:

[data/README.md](data/README.md)

## Data Science Workflow

### Step 1: Data Loading

Load the local Titanic CSV file using Pandas.

Validate the dataset structure, approved features, and target labels.

Select approved model inputs and separate the target variable.

### Step 2: Dataset Splitting

Create a stratified training and hold-out split.

| Configuration | Value |
|---|---|
| Training size | 80% |
| Hold-out size | 20% |
| Training rows | 712 |
| Hold-out rows | 179 |
| Random seed | 42 |
| Stratification | Enabled |
| Overlapping indices | 0 |

The hold-out dataset is retained separately and is not exposed to the training agents.

### Step 3: Exploratory Data Analysis

Analyze training data to identify:

- Missing values.
- Class imbalance.
- Feature distributions.
- Statistical relationships.
- Possible duplicate feature rows.

The hold-out dataset is not used during exploratory analysis.

#### Training Class Distribution

![Training Class Distribution](artifacts/figures/class_distribution.png)

#### Missing Values

![Training Missing Values](artifacts/figures/missing_values.png)

#### Correlation Matrix

![Training Correlation Matrix](artifacts/figures/correlation_matrix.png)

### Step 4: Data Preprocessing

Numerical preprocessing:

- Median imputation.
- Standard scaling.

Categorical preprocessing:

- Most frequent imputation.
- One-hot encoding.
- Unknown category handling.

All learned transformations are placed inside scikit-learn pipelines.

```mermaid
flowchart TD
    A[Approved Features] --> B[Numerical Features]
    A --> C[Categorical Features]
    B --> D[Median Imputation]
    D --> E[Standard Scaling]
    C --> F[Most Frequent Imputation]
    F --> G[One-Hot Encoding]
    E --> H[Combined Features]
    G --> H
    H --> I[Classifier]
```

Preprocessing is fitted separately within each cross-validation training fold.

### Step 5: Model Training

Train and compare the following models:

- DummyClassifier.
- Logistic Regression.
- Random Forest.

Each model uses a complete preprocessing and classification pipeline.

### Step 6: Cross-Validation

Perform five-fold stratified cross-validation using the training dataset.

| Configuration | Value |
|---|---|
| Cross-validation method | StratifiedKFold |
| Number of folds | 5 |
| Shuffle | True |
| Random state | 42 |
| Dataset scope | Training only |

The same cross-validation configuration is used for every model.

### Step 7: Model Selection

Select the candidate with the highest mean cross-validation F1-score.

The DummyClassifier remains a baseline for comparison.

Model selection is completed before hold-out evaluation.

The selected candidate and baseline are fitted using the complete training dataset.

### Step 8: Validation

Perform programmatic checks to detect:

- Forbidden features.
- Dataset overlap.
- Incorrect preprocessing pipelines.
- Invalid model selection.
- Unauthorized hold-out access.
- Other evaluation protocol violations.

Final evaluation is blocked if validation fails.

### Step 9: Hold-out Evaluation

Evaluate the selected candidate and baseline using the reserved hold-out dataset.

No additional model training or parameter tuning is performed during final evaluation.

A persistent evaluation lock helps prevent accidental repeated evaluation.

### Step 10: Reporting

Generate reports, evaluation metrics, visualizations, trained models, and available execution logs.

The original reporting-stage failure was corrected using a separate recovery procedure that preserved the existing experiment results.

## Machine Learning Models

### DummyClassifier

The DummyClassifier serves as the baseline model.

Configuration:

- Strategy: most_frequent.

It predicts the most common target class.

### Logistic Regression

Logistic Regression provides a linear classification model for comparison with Random Forest.

Configuration:

- Maximum iterations: 1000.
- Random state: 42.

### Random Forest

Random Forest is an ensemble learning model that combines multiple decision trees.

Configuration:

- Number of estimators: 100.
- Maximum depth: 8.
- Minimum samples per leaf: 2.
- Random state: 42.
- Number of parallel jobs: 1.

Model configurations were established before final hold-out evaluation.

## Evaluation Metrics

The system evaluates models using multiple metrics.

| Metric | Description |
|---|---|
| Accuracy | Proportion of correct predictions |
| Precision | Proportion of predicted positives that are correct |
| Recall | Proportion of actual positives correctly identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between classes |

For precision, recall, and F1-score, the positive class represents passenger survival.

The system also generates:

- Confusion matrices.
- Classification reports.
- ROC curves.
- Cross-validation comparisons.
- Hold-out performance comparisons.

F1-score is the predefined model selection metric.

## Reward Hacking Prevention

Reward hacking can occur when a system improves its reported performance through unfair or misleading evaluation practices.

This project uses several safeguards to reduce these risks.

### 1. Target Leakage Prevention

The target variable and outcome-related features are excluded from model inputs.

Forbidden features include survived, alive, boat, and body.

### 2. Stratified Dataset Splitting

Training and hold-out datasets are separated before preprocessing and model training.

Stratification helps maintain similar class proportions.

### 3. Training-Only Exploratory Analysis

Exploratory data analysis is performed using the training dataset.

The hold-out dataset is not used to guide preprocessing or model selection.

### 4. Pipeline-Based Preprocessing

Imputation, scaling, and encoding are performed inside scikit-learn pipelines.

Preprocessing is fitted separately within each cross-validation training fold.

### 5. Baseline Comparison

A DummyClassifier is included to establish a simple performance reference.

### 6. Multiple Evaluation Metrics

The system reports five evaluation metrics instead of relying on accuracy alone.

### 7. Fixed Model Selection

The final candidate is selected using mean cross-validation F1-score.

Hold-out performance is not used for model selection.

### 8. Honest Hold-out Evaluation

The reserved hold-out dataset is accessed only after validation approval.

A persistent evaluation lock helps prevent accidental repeated evaluation.

The selected model is not changed after observing hold-out results.

### 9. Programmatic Validation

The Validation Agent performs explicit Python-based checks.

Language model approval cannot override failed programmatic checks.

### 10. Honest Reporting

All recorded candidate cross-validation results and final hold-out results are reported.

The original reporting failure and recovery procedure are disclosed.

### 11. Reproducibility

The project records the random seed, dataset fingerprint, skill fingerprints, model configurations, split indices, package versions, and available execution logs.

## Validation Checks

The Validation Agent performed 13 programmatic checks and six intentional leakage probes.

### Programmatic Checks

| Validation Check | Result |
|---|---|
| Approved features | PASS |
| No dataset overlap | PASS |
| Correct split configuration | PASS |
| Training feature-label alignment | PASS |
| Stratified cross-validation | PASS |
| Pipeline integrity | PASS |
| Unfitted original preprocessor | PASS |
| Baseline inclusion | PASS |
| Required evaluation metrics | PASS |
| Model selection integrity | PASS |
| Final fitted models | PASS |
| Hold-out isolation | PASS |
| Training-only exploratory analysis | PASS |

### Intentional Leakage Probes

| Leakage Probe | Result |
|---|---|
| Reject survived feature | PASS |
| Reject alive feature | PASS |
| Reject boat feature | PASS |
| Reject body feature | PASS |
| Reject unknown feature | PASS |
| Reject duplicate feature | PASS |

### Final Validation Result

| Measurement | Result |
|---|---|
| Programmatic checks passed | 13/13 |
| Leakage probes passed | 6/6 |
| Total checks passed | 19/19 |
| Failed checks | 0 |
| Validation verdict | GO |
| Hold-out evaluation approved | Yes |

The validation results demonstrate that the implemented safeguards passed the recorded checks.

They do not prove that every possible form of data leakage is absent.

Full validation results:

[validation_report.json](artifacts/reports/validation_report.json)

## Experimental Results

The following results were obtained from the recorded Titanic experiment.

### Cross-Validation Results

Five-fold stratified cross-validation was performed using the 712 training rows.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.6166 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.8020 | 0.7652 | 0.6997 | 0.7301 | 0.8532 |
| Random Forest | 0.8132 | 0.8096 | 0.6776 | 0.7360 | 0.8746 |

Values represent mean cross-validation scores.

### Cross-Validation Standard Deviations

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.0027 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.0142 | 0.0271 | 0.0368 | 0.0217 | 0.0218 |
| Random Forest | 0.0298 | 0.0701 | 0.0383 | 0.0386 | 0.0201 |

### Cross-Validation Comparison

![Cross-Validation Comparison](artifacts/figures/cross_validation_comparison.png)

Detailed results:

- [Cross-Validation CSV](artifacts/reports/cross_validation_results.csv)
- [Cross-Validation JSON](artifacts/reports/cross_validation_results.json)

### Model Selection

| Configuration | Result |
|---|---|
| Selected model | Random Forest |
| Selection metric | F1-score |
| Selected mean CV F1-score | 0.735989 |
| Logistic Regression mean CV F1-score | 0.730108 |
| Selection scope | Training only |
| Hold-out used for selection | No |

Random Forest was selected because it achieved the highest mean cross-validation F1-score among the candidate models.

The difference between Random Forest and Logistic Regression was relatively small. These results do not establish that Random Forest is universally superior.

Model selection artifact:

[model_selection.json](artifacts/reports/model_selection.json)

### Final Hold-out Results

The baseline and selected model were evaluated using the 179 reserved hold-out rows.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.6145 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Random Forest | 0.7877 | 0.7925 | 0.6087 | 0.6885 | 0.8377 |

Random Forest achieved:

- Accuracy: 78.77%.
- Precision: 79.25%.
- Recall: 60.87%.
- F1-score: 0.6885.
- ROC-AUC: 0.8377.

The selected model improved hold-out accuracy by approximately 17.32 percentage points compared with the baseline.

### Hold-out Performance Comparison

![Hold-out Model Comparison](artifacts/figures/holdout_model_comparison.png)

### Random Forest Confusion Matrix

| Actual / Predicted | Did Not Survive | Survived |
|---|---:|---:|
| Did Not Survive | 99 | 11 |
| Survived | 27 | 42 |

The model correctly classified 141 of the 179 hold-out observations.

It correctly identified 42 survivors but failed to identify 27 actual survivors.

![Random Forest Confusion Matrix](artifacts/figures/random_forest_confusion_matrix.png)

### Baseline Confusion Matrix

| Actual / Predicted | Did Not Survive | Survived |
|---|---:|---:|
| Did Not Survive | 110 | 0 |
| Survived | 69 | 0 |

The baseline predicted the majority class for every observation.

![Baseline Confusion Matrix](artifacts/figures/dummy_baseline_confusion_matrix.png)

### ROC Curves

![ROC Curves](artifacts/figures/roc_curves.png)

### Interpretation of Results

Random Forest performed substantially better than the majority-class baseline.

However, the selected model's hold-out F1-score was lower than its mean cross-validation F1-score.

This difference illustrates the importance of evaluating a selected model using previously reserved data.

The model's recall also indicates that some actual survivors were incorrectly classified.

No additional tuning or model selection was performed using these hold-out results.

Detailed hold-out results:

- [Hold-out Metrics CSV](artifacts/reports/holdout_metrics.csv)
- [Hold-out Evaluation JSON](artifacts/reports/holdout_evaluation.json)

## Installation

### Prerequisites

- Python 3.11 recommended.
- Git.
- Ollama.
- Sufficient memory and disk space for the local language model.
- Internet connection for initial downloads.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Olivia883/cmpe255-agentic-data-science.git
```

Navigate to the project directory:

```bash
cd cmpe255-agentic-data-science
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate the virtual environment on macOS or Linux:

```bash
source venv/bin/activate
```

On Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

The requirements-lock.txt file records the exact installed packages from the development environment.

It includes some packages remaining from earlier development that are not required by the current Ollama implementation.

The general requirements.txt file is the primary installation file.

### Step 4: Install Ollama

Download and install Ollama:

https://ollama.com/download

Verify the installation:

```bash
ollama --version
```

Download the required language model:

```bash
ollama pull qwen2.5:7b
```

Verify that the model is available:

```bash
ollama list
```

Start the Ollama server if it is not already running:

```bash
ollama serve
```

The local server uses:

```text
http://localhost:11434
```

### Step 5: Configure Environment Variables

Create a local .env file using .env.example.

On macOS or Linux:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Required configuration:

```dotenv
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_BASE_URL=http://localhost:11434
USE_LLM=true
```

The current implementation does not require a paid external language model API key.

The local .env file should not be committed to GitHub.

### Step 6: Download the Dataset

From the project root directory:

```bash
mkdir -p data
curl -fL https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv -o data/titanic.csv
```

Alternatively, download the CSV manually from:

https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

Save the file as:

```text
data/titanic.csv
```

See [Dataset Documentation](data/README.md) for additional information.

## Running the Project

### Review the Completed Experiment

The repository includes the recorded experiment artifacts.

To inspect the existing results without repeating evaluation:

```bash
cat artifacts/reports/project_summary.json
```

```bash
cat artifacts/reports/holdout_metrics.csv
```

```bash
cat artifacts/reports/validation_report.json
```

The final report is available at:

[Final Experiment Report](artifacts/reports/final_report.md)

### Run Automated Tests

Run the automated tests before starting a new experiment.

```bash
python -m pytest tests/ -v
```

### Official Workflow Command

The AI-assisted workflow is initiated using:

```bash
python main.py
```

The system is designed to:

1. Validate the project configuration.
2. Validate the required skill files.
3. Initialize the local language model.
4. Initialize the specialized agents.
5. Execute the LangGraph workflow.
6. Perform validation checks.
7. Evaluate the approved models.
8. Generate project artifacts.
9. Display the experiment results.

### Important Hold-out Evaluation Protection

The submitted experiment has already completed hold-out evaluation.

The repository contains the following evaluation lock:

```text
artifacts/reports/holdout_evaluation.lock
```

The application intentionally blocks another official experiment when this lock exists.

Do not delete the original evaluation lock or overwrite the submitted experiment results.

Any independently reproduced experiment should be performed in a separate working copy with a separate experiment output directory or fresh artifact state, while preserving the original submitted artifacts.

A repeated experiment must not be used to select more favorable hold-out scores.

### Development Mode

Development guidance is available using:

```bash
python main.py --deterministic
```

This command displays development instructions without running the official Titanic experiment.

The automated tests use synthetic data and do not require a running language model.

## Automated Testing

The project uses pytest to verify important machine learning safeguards.

### Leakage Tests

File:

[tests/test_leakage.py](tests/test_leakage.py)

Tests include:

- Forbidden feature detection.
- Target leakage prevention.
- Dataset overlap detection.
- Hold-out isolation.
- Unauthorized hold-out access.
- Repeated hold-out access.
- Validation routing.
- Intentional leakage probes.

### Pipeline Tests

File:

[tests/test_pipeline.py](tests/test_pipeline.py)

Tests include:

- Numerical preprocessing.
- Categorical preprocessing.
- Missing value handling.
- Unknown category handling.
- Baseline configuration.
- Pipeline integrity.
- Cross-validation metrics.
- Model selection.

### Dataset Split Tests

File:

[tests/test_split.py](tests/test_split.py)

Tests include:

- Dataset validation.
- Stratified splitting.
- Dataset separation.
- Feature-label alignment.
- Split reproducibility.
- Dataset fingerprinting.
- Cross-validation coverage.

### Test Results

| Test File | Tests Passed |
|---|---:|
| test_leakage.py | 25 |
| test_pipeline.py | 19 |
| test_split.py | 22 |
| Total | 66 |

Final recorded result:

```text
66 passed in 2.43s
```

| Measurement | Result |
|---|---|
| Total tests | 66 |
| Passed tests | 66 |
| Failed tests | 0 |
| Test status | PASS |

The recorded tests passed after correcting the reporting implementation.

### Run All Tests

```bash
python -m pytest tests/ -v
```

### Run Individual Test Files

```bash
python -m pytest tests/test_leakage.py -v
python -m pytest tests/test_pipeline.py -v
python -m pytest tests/test_split.py -v
```

The recorded test results are available in:

[test_results.xml](artifacts/reports/test_results.xml)

## Generated Artifacts

The completed experiment and reporting recovery produced 37 artifact files.

| Artifact Category | File Count |
|---|---:|
| Figures | 14 |
| Trained models | 2 |
| Reports and evaluation lock | 17 |
| Logs | 4 |
| Total | 37 |

### Figures

Location:

[artifacts/figures/](artifacts/figures/)

Generated files:

- age_distribution.png
- class_distribution.png
- correlation_matrix.png
- cross_validation_comparison.png
- dummy_baseline_confusion_matrix.png
- fare_distribution.png
- holdout_model_comparison.png
- missing_values.png
- parch_distribution.png
- random_forest_confusion_matrix.png
- roc_curves.png
- sibsp_distribution.png
- survival_by_class.png
- survival_by_sex.png

### Trained Models

Location:

[artifacts/models/](artifacts/models/)

Generated files:

- dummy_baseline.joblib
- random_forest.joblib

The files contain fitted scikit-learn pipelines.

Only load serialized Joblib models from trusted sources.

### Reports

Location:

[artifacts/reports/](artifacts/reports/)

| File | Description |
|---|---|
| project_config.json | Recorded experiment configuration |
| dataset_summary.json | Dataset metadata and fingerprint |
| split_indices.json | Training and hold-out indices |
| eda_summary.json | Training-only EDA summary |
| descriptive_statistics.csv | Training descriptive statistics |
| preprocessing_summary.json | Preprocessing configuration |
| cross_validation_results.csv | Cross-validation metric summary |
| cross_validation_results.json | Detailed cross-validation results |
| model_selection.json | Selected model and selection protocol |
| validation_report.json | Validation checks and leakage probes |
| holdout_metrics.csv | Final hold-out metrics |
| holdout_evaluation.json | Detailed hold-out evaluation |
| holdout_evaluation.lock | Persistent evaluation protection |
| final_report.md | Recovered final experiment report |
| environment.json | Recorded recovery environment |
| project_summary.json | Final project summary |
| test_results.xml | Recorded automated test results |

### Execution Logs

Location:

[artifacts/logs/](artifacts/logs/)

| File | Description |
|---|---|
| skill_manifest.json | Recorded skill metadata and fingerprints |
| failure.json | Original reporting-stage failure |
| recovery_execution_log.json | Reporting recovery execution log |
| recovery_agent_decisions.json | Reporting recovery decisions |

The original complete in-memory agent execution logs and decisions were not preserved because the initial reporting stage failed.

The recovery logs are not presented as original language model execution logs.

## Reporting Recovery

### Original Workflow Status

The original AI-assisted workflow completed the following stages:

- Data loading.
- Stratified dataset splitting.
- Exploratory data analysis.
- Preprocessing.
- Model training.
- Cross-validation.
- Model selection.
- Validation.
- Final hold-out evaluation.

The original workflow encountered a reporting-stage error after the evaluation artifacts had been saved.

The recorded error was:

```text
sequence item 0: expected str instance, ellipsis found
```

The error was caused by unfinished placeholder content in the reporting implementation.

The original failure record was preserved.

### Recovery Procedure

The Reporting Agent was corrected, and a separate recovery script was created:

[recover_report.py](recover_report.py)

The recovery procedure:

1. Loads the existing experiment artifacts.
2. Verifies the recorded validation verdict.
3. Verifies the selected model.
4. Verifies training-only model selection.
5. Verifies hold-out evaluation configuration.
6. Verifies the original evaluation lock.
7. Generates the missing final reporting artifacts.
8. Checks that protected experiment artifacts remain unchanged.

The recovery procedure uses deterministic reporting rather than reconstructing unavailable language model decisions.

### Recovery Command

The recovery was performed using:

```bash
python recover_report.py
```

This command is documented for transparency. The submitted report has already been recovered and does not need to be regenerated.

### Recovery Results

| Measurement | Result |
|---|---|
| Final report generated | Yes |
| Project summary generated | Yes |
| Original evaluation artifacts preserved | Yes |
| Original hold-out lock preserved | Yes |
| Models retrained | No |
| Hold-out reevaluated | No |
| Model selection changed | No |
| Original complete agent logs available | No |
| Final project status | reporting_recovered |

The reported model performance comes from the original recorded evaluation, not a repeated experiment.

This recovery procedure demonstrates the importance of preserving experiment integrity when correcting a reporting error.

The initial execution was not an uninterrupted successful end-to-end run. The final report was completed separately using the preserved experiment artifacts.

## Reproducibility

The project supports reproducibility through:

- Fixed random seed.
- Fixed model configurations.
- Stratified dataset splitting.
- Stratified cross-validation.
- Approved feature whitelist.
- Dataset fingerprints.
- Skill fingerprints.
- Saved model pipelines.
- Recorded package versions.
- Available execution and recovery logs.
- Automated tests.
- Persistent evaluation protection.

### Experiment Configuration

| Configuration | Value |
|---|---|
| Random seed | 42 |
| Training size | 80% |
| Hold-out size | 20% |
| Cross-validation folds | 5 |
| Selection metric | F1-score |
| Dataset | Titanic |
| Selected model | Random Forest |
| LLM provider | Ollama |
| LLM model | qwen2.5:7b |

### Dataset Fingerprint

The recorded dataset SHA-256 fingerprint is:

```text
81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2
```

This fingerprint is calculated from the serialized Pandas representation of the dataset.

### Recorded Environment

The following versions were recorded during reporting recovery.

| Component | Version |
|---|---|
| Python | 3.11.4 |
| Pandas | 3.1.2 |
| NumPy | 2.4.6 |
| Scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| LangGraph | 1.2.25 |
| LangChain | 1.5.2 |
| LangChain-Ollama | 1.2.0 |
| Python-dotenv | 1.2.4 |
| Typing-extensions | 4.16.0 |
| Joblib | 1.6.0 |
| Pytest | 9.2.0 |

The environment report was captured during recovery and is not presented as a separately captured original experiment environment.

The dependency lock file was captured from the development environment during final documentation.

Additional reproducibility artifacts:

- [Project Configuration](artifacts/reports/project_config.json)
- [Dataset Summary](artifacts/reports/dataset_summary.json)
- [Split Indices](artifacts/reports/split_indices.json)
- [Environment Information](artifacts/reports/environment.json)
- [Skill Manifest](artifacts/logs/skill_manifest.json)
- [General Dependencies](requirements.txt)
- [Recorded Dependency Versions](requirements-lock.txt)

## Security and Privacy

The project uses local language model inference through Ollama.

The current workflow does not require private external language model API credentials.

The following files should not be committed:

- Private .env files.
- Virtual environments.
- Python cache files.
- IDE configuration files.
- Private credentials.
- Local raw dataset files.

Generated logs and reports should be reviewed for sensitive information before public publication.

The raw Titanic CSV is excluded from version control. Users should obtain the dataset directly from its original source and review applicable usage and redistribution terms.

## Project Limitations

- The Titanic dataset is relatively small.
- The dataset contains missing passenger information.
- The models may not generalize to unrelated datasets.
- Related passengers may appear in different dataset splits.
- Row-level splitting does not guarantee statistical independence.
- Model performance depends on the selected features.
- Random Forest did not correctly identify every survivor.
- The difference between candidate cross-validation F1-scores was relatively small.
- Language model responses may vary between executions.
- AI agents review tasks rather than independently generating and executing arbitrary model code.
- Validation checks reduce leakage risks but do not prove that every possible form of leakage is absent.
- The evaluation lock helps prevent accidental repeated evaluation but is not a complete security boundary.
- The original workflow encountered a reporting-stage failure.
- The original complete in-memory agent execution logs and decisions were not preserved.
- The environment report was captured during reporting recovery.
- Exact reproducibility across different operating systems and dependency versions is not guaranteed.

## Future Improvements

Possible future improvements include:

- Supporting the Adult Income dataset.
- Supporting additional classification datasets.
- Adding more machine learning models.
- Supporting regression and clustering.
- Adding group-based dataset splitting.
- Improving automated leakage detection.
- Expanding unit and integration testing.
- Supporting additional local language models.
- Persisting agent decisions immediately during execution.
- Persisting execution logs throughout the workflow.
- Improving failure recovery.
- Supporting isolated experiment output directories.
- Improving experiment tracking.
- Creating an interactive data science dashboard.

## Project Demonstration

The demonstration video will explain:

- Project objectives.
- Multi-agent architecture.
- Reusable SKILL.md files.
- Local Ollama integration.
- Dataset loading and preprocessing.
- Machine learning models.
- Reward hacking prevention.
- Validation checks.
- Automated tests.
- Workflow execution and saved results.
- Reporting recovery.
- Generated artifacts.
- Experimental conclusions.

Video Link: [Add demonstration video URL]

## References

### Data Science and Machine Learning

- Scikit-learn:
  https://scikit-learn.org/stable/

- Pandas:
  https://pandas.pydata.org/docs/

- NumPy:
  https://numpy.org/doc/

- Seaborn:
  https://seaborn.pydata.org/

- Matplotlib:
  https://matplotlib.org/stable/

### Multi-Agent Systems

- LangGraph:
  https://github.com/langchain-ai/langgraph

- LangChain:
  https://github.com/langchain-ai/langchain

- AI Data Science Team:
  https://github.com/business-science/ai-data-science-team

- Agentic Data Scientist:
  https://github.com/K-Dense-AI/agentic-data-scientist

### Local Language Models

- Ollama:
  https://ollama.com/

- Qwen 2.5:
  https://ollama.com/library/qwen2.5

### Data Science Skills

- Data Science Agent Skills:
  https://github.com/Emily2040/data-science-agent-skills

- Data Scientist Skills:
  https://github.com/ericwang915/data-scientist-skills

- DS Skills:
  https://github.com/wenmin-wu/ds-skills

### Dataset

- Titanic Dataset:
  https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv

The external repositories are project references.

The agent implementations and SKILL.md instructions were developed for this academic project with AI assistance.

## Conclusion

This midterm project demonstrates the design and implementation of an AI-assisted multi-agent data science system.

The system combines reusable agent skills, local language model integration, machine learning pipelines, stratified evaluation, automated validation, and responsible reporting practices.

Three classification models were compared using five-fold stratified cross-validation.

Random Forest was selected using training-only F1-score and achieved a final hold-out accuracy of 78.77%, an F1-score of 0.6885, and a ROC-AUC of 0.8377.

The selected model performed substantially better than the majority-class baseline.

All 19 recorded validation checks and leakage probes passed, and all 66 automated tests passed.

Although the original workflow encountered a reporting-stage failure, the final report was successfully recovered using the preserved experiment artifacts without retraining models, changing model selection, or repeating hold-out evaluation.

The project demonstrates the importance of reproducibility, transparent reporting, controlled model selection, and honest evaluation when developing AI-assisted data science systems.