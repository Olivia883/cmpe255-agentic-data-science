# Generates factual project reports, visualizations,
# validation summaries and reproducibility artifacts.

import matplotlib

# Use non-GUI backend for saving plots
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import platform
import importlib.metadata
from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
    FEATURES,
    METRICS,
    RANDOM_STATE,
    CV_FOLDS,
    TEST_SIZE,
)

class ReportingAgent(BaseAgent):
    # Creates reports, charts, and project files
    def __init__(self, llm=None):
        super().__init__(
            name="Reporting Agent",
            skill_name="reporting",
            llm=llm,
        )

        # Output folders
        self.reports_dir = ARTIFACTS_DIR / "reports"
        self.logs_dir = ARTIFACTS_DIR / "logs"
        self.figures_dir = ARTIFACTS_DIR / "figures"

        # Create folders if they don't exist
        for directory in [
            self.reports_dir,
            self.logs_dir,
            self.figures_dir,
        ]:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

    @staticmethod
    def create_cv_table(cv_results):
        # Create a markdown table for CV results

        if not cv_results:
            return "Cross-validation results are unavailable."

        lines = [
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]

        for name, metrics in cv_results.items():

            # Format metric values
            values = [
                f"{metrics[metric]['mean']:.4f} "
                f"± {metrics[metric]['std']:.4f}"
                for metric in METRICS
            ]

            lines.append(
                f"| {name} | "
                + " | ".join(values)
                + " |"
            )

        return "\n".join(lines)

    @staticmethod
    def create_holdout_table(results):
        # Create a markdown table for test results

        if not results:
            return "Hold-out results are unavailable."

        lines = [
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|",
        ]

        for name, result in results.items():
            # Format evaluation metrics
            values = [
                f"{result['metrics'][metric]:.4f}"
                for metric in METRICS
            ]

            lines.append(
                f"| {name} | "
                + " | ".join(values)
                + " |"
            )

        return "\n".join(lines)

    @staticmethod
    def create_validation_table(report):
        # Create validation results table

        lines = [
            "| Validation Check | Result |",
            "|---|---|",
        ]

        # Combine validation checks
        checks = {
            **report.get("checks", {}),
            **report.get("leakage_probes", {}),
        }

        if not checks:
            return "Validation results are unavailable."

        for name, passed in checks.items():
            readable = name.replace("_", " ").title()

            # Show pass or fail
            status = "PASS" if passed else "FAIL"

            lines.append(
                f"| {readable} | {status} |"
            )

        return "\n".join(lines)

    def plot_cv_comparison(self, cv_results):
        # Create comparison chart for CV scores

        if not cv_results: return

        # Store average scores
        means = pd.DataFrame({
            name: {
                metric: values["mean"]
                for metric, values in metrics.items()
            }
            for name, metrics in cv_results.items()
        })

        # Store score variation
        deviations = pd.DataFrame({
            name: {
                metric: values["std"]
                for metric, values in metrics.items()
            }
            for name, metrics in cv_results.items()
        })

        # Create bar chart
        ax = means.plot(
            kind="bar",
            yerr=deviations,
            capsize=3,
            figsize=(11, 6),
        )

        ax.set_title(
            "Training Cross-Validation Comparison"
        )
        ax.set_ylabel("Mean Score")
        ax.set_ylim(0, 1.2)

        plt.xticks(rotation=0)
        plt.tight_layout()

        # Save chart image
        plt.savefig(
            self.figures_dir
            / "cross_validation_comparison.png",
            dpi=200,
        )

        plt.close()

    @staticmethod
    def generate_conclusion(state):
        # Create final project conclusion

        evaluation = state.get("evaluation_results")

        # No conclusion if evaluation was skipped
        if not evaluation:
            return (
                "Hold-out evaluation was not performed. "
                "No final model performance claims can be made."
            )

        selected = state["selected_model"]
        results = evaluation["results"]

        # Selected model metrics
        metrics = results[selected]["metrics"]

        # Baseline model metrics
        baseline = results["dummy_baseline"]["metrics"]

        # Compare F1 scores
        difference = metrics["f1"] - baseline["f1"]

        if difference > 0:
            # Model beat the baseline
            comparison = (
                "The selected model exceeded the baseline "
                "in hold-out F1-score."
            )

        elif difference < 0:
            # Model performed worse than baseline
            comparison = (
                "The selected model performed below the "
                "baseline in hold-out F1-score."
            )

        else:
            # Model matched baseline
            comparison = (
                "The selected model matched the baseline "
                "in hold-out F1-score."
            )

        # Return summary text
        return (
            f"The selected model was {selected}. "
            f"Hold-out accuracy was {metrics['accuracy']:.4f}, "
            f"precision was {metrics['precision']:.4f}, "
            f"recall was {metrics['recall']:.4f}, "
            f"F1-score was {metrics['f1']:.4f}, "
            f"and ROC-AUC was {metrics['roc_auc']:.4f}. "
            f"{comparison} "
            f"The F1 difference was {difference:+.4f}. "
            "These results do not guarantee generalization "
            "to other populations."
        )

    def generate_report(self, state):
        # Build the final markdown report

        split = state.get("split_summary", {})
        validation = state.get("validation_report", {})
        evaluation = state.get("evaluation_results", {})
        cv_results = state.get("cv_results", {})

        decisions = state.get("agent_decisions", [])
        recovered = state.get("reporting_recovery", False)

        # Detect execution mode
        if recovered:
            execution_mode = (
                "Reporting-only recovery from saved artifacts"
            )

        elif decisions and all(
            decision.get("mode") == "llm"
            for decision in decisions
        ):
            execution_mode = "LLM-assisted"

        else:
            execution_mode = "Deterministic or mixed"

        # Build report sections
        sections = [
            "# CMPE 255 - Agentic Data Science System",

            "## 1. Project Overview",

            "This project implements a multi-agent data "
            "science system using the Titanic dataset. "
            "The system uses SKILL.md instructions, "
            "machine learning pipelines, independent "
            "validation, and protected hold-out evaluation.",

            f"- Run ID: {state.get('run_id', 'Unavailable')}\n"
            f"- Reporting mode: {execution_mode}\n"
            f"- Status: {state.get('status', 'Unknown')}",

            "## 2. System Architecture",

            "The system consists of eight agents that "
            "perform different data science responsibilities.",

            "| Agent | Responsibility |\n"
            "|---|---|\n"
            "| Supervisor Agent | Coordinates the workflow |\n"
            "| Data Loading Agent | Loads and splits the dataset |\n"
            "| EDA Agent | Analyzes training data |\n"
            "| Preprocessing Agent | Creates preprocessing pipelines |\n"
            "| Modeling Agent | Trains and compares models |\n"
            "| Validation Agent | Checks protocol and leakage |\n"
            "| Evaluation Agent | Evaluates the protected hold-out set |\n"
            "| Reporting Agent | Generates final project artifacts |",

            "## 3. Dataset",

            f"- Dataset: {split.get('dataset', 'Titanic')}\n"
            f"- Source: {split.get('source', 'Unavailable')}\n"
            f"- Local path: {split.get('local_path', 'Unavailable')}\n"
            f"- Loading method: {split.get('loading_method', 'Unavailable')}\n"
            f"- Total rows: {split.get('total_rows', 'Unavailable')}\n"
            f"- Training rows: {split.get('training_rows', 'Unavailable')}\n"
            f"- Hold-out rows: {split.get('holdout_rows', 'Unavailable')}\n"
            f"- Target: {split.get('target', 'Unavailable')}\n"
            f"- Random seed: {split.get('random_state', RANDOM_STATE)}\n"
            f"- Hold-out proportion: {split.get('test_size', TEST_SIZE):.0%}\n"
            f"- Stratification verified: "
            f"{split.get('stratification_verified', 'Unavailable')}\n"
            f"- Overlapping indices: "
            f"{split.get('overlapping_indices', 'Unavailable')}\n"
            f"- Cross-validation folds: {CV_FOLDS}\n"
            "- Model selection metric: F1-score",

            "### Approved Model Features",

            ", ".join(
                split.get("features", FEATURES)
            ),

            "### Dataset Fingerprint",

            f"`{split.get('dataset_sha256', 'Unavailable')}`",

            "## 4. Exploratory Data Analysis",

            "Exploratory data analysis is performed on "
            "training data only. The analysis examines "
            "class distribution, missing values, numerical "
            "features, and relationships between features "
            "and passenger survival.",

            "The hold-out dataset is not used for "
            "exploratory analysis.",

            "![Class distribution]"
            "(../figures/class_distribution.png)",

            "![Missing values]"
            "(../figures/missing_values.png)",

            "![Correlation matrix]"
            "(../figures/correlation_matrix.png)",

            "![Survival by passenger class]"
            "(../figures/survival_by_class.png)",

            "![Survival by sex]"
            "(../figures/survival_by_sex.png)",

            "## 5. Preprocessing and Methodology",

            "The dataset is divided using a stratified "
            "train-test split. Exploratory data analysis, "
            "preprocessing, cross-validation, and model "
            "selection are restricted to training data.",

            "Numerical features use median imputation "
            "and standard scaling. Categorical features "
            "use most-frequent imputation and one-hot "
            "encoding.",

            "Preprocessing is integrated into machine "
            "learning pipelines to prevent information "
            "from validation folds leaking into training.",

            "The candidate model with the highest training "
            "cross-validation F1-score is selected before "
            "final hold-out evaluation.",

            "## 6. Training Cross-Validation Results",

            self.create_cv_table(cv_results),

            "The table reports mean scores and standard "
            "deviations across the cross-validation folds.",

            "## 7. Model Selection",

            f"Selected model: "
            f"**{state.get('selected_model', 'Unavailable')}**",

            "Model selection is based on training "
            "cross-validation F1-score rather than "
            "hold-out performance.",

            "## 8. Leakage Prevention and Validation",

            f"- Validation verdict: "
            f"{validation.get('verdict', 'Unavailable')}\n"
            f"- Passed checks: "
            f"{validation.get('passed_checks', 0)}"
            f"/{validation.get('total_checks', 0)}",

            self.create_validation_table(validation),

            "The system excludes forbidden features, "
            "checks split overlap, verifies stratification, "
            "and protects the hold-out dataset.",

            "Forbidden input features include survived, "
            "alive, boat, and body.",

            "The target variable is used only as the "
            "classification label.",

            "## 9. Final Hold-out Evaluation",
        ]

        # Include CV comparison when available
        if (
            cv_results
            and (
                self.figures_dir
                / "cross_validation_comparison.png"
            ).is_file()
        ):
            index = sections.index(
                "## 7. Model Selection"
            )

            sections.insert(
                index,
                "![Cross-validation comparison]"
                "(../figures/cross_validation_comparison.png)",
            )

        # Include saved evaluation results
        if evaluation:
            sections.extend([
                self.create_holdout_table(
                    evaluation["results"]
                ),

                f"- Hold-out rows: "
                f"{evaluation.get('holdout_rows')}\n"
                f"- Model selection changed: "
                f"{evaluation.get('selection_changed')}\n"
                f"- Models refitted on hold-out: "
                f"{evaluation.get('models_refitted_on_holdout')}",

                "The selected model and baseline are "
                "evaluated using the protected hold-out "
                "dataset after validation approval.",

                "![Hold-out model comparison]"
                "(../figures/holdout_model_comparison.png)",

                "![ROC curves]"
                "(../figures/roc_curves.png)",
            ])

            # Add confusion matrix results
            sections.append(
                "### Confusion Matrices"
            )

            for name, result in evaluation["results"].items():
                matrix = result.get("confusion_matrix")
                if not matrix:continue

                # Extract confusion matrix values
                true_negative = matrix[0][0]
                false_positive = matrix[0][1]
                false_negative = matrix[1][0]
                true_positive = matrix[1][1]
                sections.extend([
                    f"#### {name}",

                    "| Actual / Predicted | Not Survived | Survived |\n"
                    "|---|---:|---:|\n"
                    f"| Not Survived | {true_negative} | "
                    f"{false_positive} |\n"
                    f"| Survived | {false_negative} | "
                    f"{true_positive} |",
                ])

                # Include confusion matrix figure
                figure_name = (
                    f"{name}_confusion_matrix.png"
                )

                if (
                    self.figures_dir / figure_name
                ).is_file():
                    sections.append(
                        f"![{name} confusion matrix]"
                        f"(../figures/{figure_name})"
                    )
        else:
            sections.append(
                "Hold-out evaluation was not performed."
            )

        # Include agent decision information
        sections.append(
            "## 10. Agent Decisions"
        )

        if recovered:
            sections.append(
                "The original in-memory agent decisions "
                "were unavailable during reporting recovery. "
                "Recovery decisions are recorded separately "
                "from the original experiment."
            )

        elif decisions:
            decision_lines = [
                "| Agent | Verdict | Reason |",
                "|---|---|---|",
            ]

            for decision in decisions:
                agent = str(
                    decision.get("agent", "Unknown")
                ).replace("|", "\\|")

                verdict = str(
                    decision.get("verdict", "Unknown")
                ).replace("|", "\\|")

                reason = str(
                    decision.get("reason", "Unavailable")
                ).replace("|", "\\|").replace("\n", " ")

                decision_lines.append(
                    f"| {agent} | {verdict} | {reason} |"
                )

            sections.append(
                "\n".join(decision_lines)
            )

        else:
            sections.append(
                "Agent decision information is unavailable."
            )

        # Include conclusion and limitations
        sections.extend([
            "## 11. Conclusion",
            self.generate_conclusion(state),
            "## 12. Limitations",

            "- The Titanic dataset represents a historical event.\n"
            "- Some passenger information is missing.\n"
            "- Passenger observations may not be independent.\n"
            "- Results may not generalize to other populations.\n"
            "- Automated checks cannot guarantee the absence "
            "of every possible form of leakage.\n"
            "- LLM decisions may contain interpretation errors.\n"
            "- Agents review and coordinate controlled Python "
            "operations rather than independently generating "
            "all machine learning code.",

            "## 13. Reproducibility",

            "The project records dataset fingerprints, split "
            "indices, model selection results, evaluation "
            "metrics, validation checks, and environment "
            "information.",

            "The hold-out evaluation lock prevents repeated "
            "evaluation through the standard workflow.",

            "### Generated Artifacts",

            "- Dataset summary\n"
            "- Dataset split indices\n"
            "- Exploratory data analysis figures\n"
            "- Descriptive statistics\n"
            "- Preprocessing summary\n"
            "- Cross-validation results\n"
            "- Model selection results\n"
            "- Validation report\n"
            "- Trained machine learning models\n"
            "- Hold-out evaluation results\n"
            "- Confusion matrices and ROC curves\n"
            "- Environment information\n"
            "- Final project report",
        ])

        # Document reporting recovery
        if recovered:
            sections.extend([
                "## 14. Reporting Recovery",

                "The original workflow completed model "
                "evaluation but encountered a Python error "
                "during report generation.",

                "The error was caused by unfinished "
                "placeholders in the Reporting Agent.",

                "This report was recovered from existing "
                "saved artifacts. No models were retrained "
                "and no hold-out predictions were repeated.",

                "The original in-memory agent decisions "
                "and execution logs were unavailable "
                "during recovery.",

                "The original failure log and hold-out "
                "evaluation lock have been preserved.",

                "Environment information was collected "
                "during reporting recovery.",
            ])

        return "\n\n".join(sections)

    def save_environment(self):
        # Save package and system information
        packages = [
            "pandas",
            "numpy",
            "scikit-learn",
            "matplotlib",
            "seaborn",
            "langgraph",
            "langchain",
            "langchain-ollama",
            "python-dotenv",
            "typing-extensions",
            "joblib",
            "pytest",
        ]

        versions = {}
        for package in packages:
            try:
                # Get installed version
                versions[package] = (
                    importlib.metadata.version(package)
                )

            except importlib.metadata.PackageNotFoundError:
                # Package not installed
                versions[package] = "not installed"

        # Save environment details
        self.write_json(
            self.reports_dir / "environment.json",
            {
                "python_version": platform.python_version(),
                "platform": platform.system(),
                "platform_release": platform.release(),
                "architecture": platform.machine(),
                "packages": versions,
            },
        )

    def run(self, state):
        # Create all final project outputs
        self.log(
            state,
            "Generating final project artifacts."
        )

        validation = state.get("validation_report", {})
        evaluation = state.get("evaluation_results", {})
        cv_results = state.get("cv_results", {})
        recovered = state.get("reporting_recovery", False)

        # Review factual reporting evidence
        self.consult_skill(
            state,
            task=(
                "Review factual project reporting. "
                "Report only available results. "
                "Do not fabricate missing evidence. "
                "Do not request repeated hold-out evaluation."
            ),
            context={
                "dataset": "Titanic",
                "selected_model": state.get(
                    "selected_model"
                ),
                "validation_verdict": validation.get(
                    "verdict"
                ),
                "passed_checks": validation.get(
                    "passed_checks"
                ),
                "total_checks": validation.get(
                    "total_checks"
                ),
                "cross_validation_available": bool(
                    cv_results
                ),
                "holdout_evaluation_available": bool(
                    evaluation
                ),
                "selection_changed": evaluation.get(
                    "selection_changed"
                ),
                "models_refitted_on_holdout": evaluation.get(
                    "models_refitted_on_holdout"
                ),
                "reporting_recovery": recovered,
                "original_agent_logs_available": not recovered,
            },
        )

        # Update workflow status
        if (
            evaluation
            and validation.get("verdict") == "GO"
        ):
            state["status"] = (
                "reporting_recovered"
                if recovered
                else "completed"
            )

        else:
            state["status"] = "validation_failed"

        # Preserve existing figures during recovery
        if not recovered:
            # Create comparison chart
            self.plot_cv_comparison(cv_results)

        # Set final report path
        report_path = (
            self.reports_dir / "final_report.md"
        )

        # Save final report
        report_path.write_text(
            self.generate_report(state),
            encoding="utf-8",
        )

        # Save environment information
        self.save_environment()

        state["report_path"] = str(report_path)
        self.log(
            state,
            f"Final report saved: {report_path.name}"
        )

        # Separate recovery logs from original logs
        if recovered:
            execution_log_name = (
                "recovery_execution_log.json"
            )

            decisions_name = (
                "recovery_agent_decisions.json"
            )

        else:
            execution_log_name = (
                "agent_execution_log.json"
            )

            decisions_name = (
                "agent_decisions.json"
            )

        # Save available execution logs
        self.write_json(
            self.logs_dir / execution_log_name,
            state.get("execution_log", []),
        )

        # Save available agent decisions
        self.write_json(
            self.logs_dir / decisions_name,
            state.get("agent_decisions", []),
        )

        # Get selected model information
        selected_model = state.get("selected_model")
        selected_metrics = (
            evaluation.get("results", {})
            .get(selected_model, {})
            .get("metrics", {})
        )

        baseline_metrics = (
            evaluation.get("results", {})
            .get("dummy_baseline", {})
            .get("metrics", {})
        )

        # Save project summary
        self.write_json(
            self.reports_dir / "project_summary.json",
            {
                "run_id": state.get("run_id"),
                "status": state["status"],
                "dataset": "Titanic",
                "selected_model": selected_model,
                "selection_metric": "f1",
                "random_state": RANDOM_STATE,
                "cv_folds": CV_FOLDS,
                "test_size": TEST_SIZE,
                "features": list(FEATURES),
                "validation_verdict": validation.get(
                    "verdict"
                ),
                "passed_checks": validation.get(
                    "passed_checks"
                ),
                "total_checks": validation.get(
                    "total_checks"
                ),
                "holdout_evaluated": bool(evaluation),
                "holdout_rows": evaluation.get(
                    "holdout_rows"
                ),
                "selection_changed": evaluation.get(
                    "selection_changed"
                ),
                "models_refitted_on_holdout": evaluation.get(
                    "models_refitted_on_holdout"
                ),
                "selected_model_metrics": selected_metrics,
                "baseline_metrics": baseline_metrics,
                "evaluation_results": evaluation.get(
                    "results", {}
                ),
                "reporting_recovery": recovered,
                "original_agent_logs_available": not recovered,
                "environment_capture": (
                    "reporting_recovery"
                    if recovered
                    else "original_reporting"
                ),
                "report_path": (
                    "artifacts/reports/final_report.md"
                ),
            },
        )

        return state