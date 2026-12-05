# Performs final hold-out evaluation only after
# successful validation and model selection.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
)

class EvaluationAgent(BaseAgent):
    # Evaluates models on hold-out data

    def __init__(self, holdout_provider, llm=None):
        super().__init__(
            name="Evaluation Agent",
            skill_name="model-evaluation",
            llm=llm,
        )

        self.holdout_provider = holdout_provider

        # Output folders
        self.figures_dir = ARTIFACTS_DIR / "figures"
        self.models_dir = ARTIFACTS_DIR / "models"
        self.reports_dir = ARTIFACTS_DIR / "reports"

        # Create folders if needed
        for directory in [
            self.figures_dir,
            self.models_dir,
            self.reports_dir,
        ]:
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

    @staticmethod
    def calculate_metrics(y_true, y_pred, y_probability):
        # Calculate evaluation metrics

        return {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),

            "precision": float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

            "recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

            "f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

            "roc_auc": float(
                roc_auc_score(
                    y_true,
                    y_probability,
                )
            ),
        }

    def plot_confusion_matrix(
        self,
        model_name,
        y_true,
        y_pred,
    ):
        # Create confusion matrix plot
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=[
                "Did Not Survive",
                "Survived",
            ],
        )

        fig, ax = plt.subplots(figsize=(7, 6))

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )

        ax.set_title(
            f"Hold-out Confusion Matrix: {model_name}"
        )

        fig.tight_layout()

        # Save confusion matrix
        fig.savefig(
            self.figures_dir
            / f"{model_name}_confusion_matrix.png",
            dpi=200,
        )

        plt.close(fig)

    def plot_roc_curves(self, y_true, probabilities):
        # Create ROC curve comparison

        fig, ax = plt.subplots(figsize=(8, 6))
        for name, probability in probabilities.items():

            # Plot ROC curve
            RocCurveDisplay.from_predictions(
                y_true,
                probability,
                name=name,
                ax=ax,
            )

        # Add random baseline
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Random reference",
        )

        ax.set_title(
            "Hold-out ROC Curve Comparison"
        )

        ax.legend()
        fig.tight_layout()

        # Save ROC figure
        fig.savefig(
            self.figures_dir / "roc_curves.png",
            dpi=200,
        )

        plt.close(fig)

    def plot_model_comparison(self, results):
        # Compare model performance

        comparison = pd.DataFrame({
            name: result["metrics"]
            for name, result in results.items()
        })

        ax = comparison.plot(
            kind="bar",
            figsize=(10, 6),
        )

        ax.set_title(
            "Hold-out Model Performance"
        )

        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)

        plt.xticks(rotation=0)
        plt.tight_layout()

        # Save comparison chart
        plt.savefig(
            self.figures_dir
            / "holdout_model_comparison.png",
            dpi=200,
        )

        plt.close()

    def save_metrics_table(self, results):
        # Save metrics as CSV
        rows = [
            {
                "model": name,
                **result["metrics"],
            }
            for name, result in results.items()
        ]

        pd.DataFrame(rows).to_csv(
            self.reports_dir / "holdout_metrics.csv",
            index=False,
        )

    def run(self, state):
        # Start hold-out evaluation

        self.log(
            state,
            "Preparing final hold-out evaluation."
        )

        validation = state.get(
            "validation_report",
            {},
        )

        # Evaluation requires validation approval
        if validation.get("verdict") != "GO":
            raise PermissionError(
                "Evaluation blocked by validation."
            )

        selected_model = state["selected_model"]
        fitted_models = state["fitted_models"]

        expected_models = {
            "dummy_baseline",
            selected_model,
        }

        # Verify expected models
        if set(fitted_models) != expected_models:
            raise ValueError(
                "Unexpected evaluation models."
            )

        # Approve evaluation protocol
        self.consult_skill(
            state,
            task="Approve final hold-out evaluation.",
            context={
                "validation_verdict": "GO",
                "selected_model": selected_model,
                "evaluation_models": sorted(
                    expected_models
                ),
                "model_selection_locked": True,
                "model_refitting_allowed": False,
                "threshold_tuning_allowed": False,
            },
        )

        # Save trained models
        for name, model in fitted_models.items():
            joblib.dump(
                model,
                self.models_dir / f"{name}.joblib",
            )

        # Prevent hold-out reuse
        lock_path = (
            self.reports_dir
            / "holdout_evaluation.lock"
        )

        try:
            with lock_path.open(
                "x",
                encoding="utf-8",
            ) as file:

                file.write(
                    f"Run ID: {state['run_id']}\n"
                    f"Selected model: {selected_model}\n"
                )

        except FileExistsError:

            # Stop if hold-out was already used
            raise RuntimeError(
                "The project hold-out has already been "
                "reserved for evaluation."
            )

        # Load hold-out dataset
        X_test, y_test = self.holdout_provider(
            validation
        )

        results = {}
        probabilities = {}

        for name, model in fitted_models.items():
            self.log(
                state,
                f"Evaluating {name}."
            )

            # Generate predictions only
            y_pred = model.predict(X_test)
            positive_index = list(
                model.classes_
            ).index(1)

            # Get class probabilities
            probability = model.predict_proba(
                X_test
            )[:, positive_index]

            # Calculate model metrics
            metrics = self.calculate_metrics(
                y_test,
                y_pred,
                probability,
            )

            results[name] = {
                "metrics": metrics,

                # Save confusion matrix
                "confusion_matrix": confusion_matrix(
                    y_test,
                    y_pred,
                    labels=[0, 1],
                ).tolist(),

                # Save classification report
                "classification_report":
                    classification_report(
                        y_test,
                        y_pred,
                        labels=[0, 1],
                        output_dict=True,
                        zero_division=0,
                    ),
            }

            probabilities[name] = probability

            # Create confusion matrix figure
            self.plot_confusion_matrix(
                name,
                y_test,
                y_pred,
            )

        # Final evaluation results
        evaluation = {
            "evaluation_scope": "holdout_only",
            "holdout_rows": int(len(X_test)),
            "selected_model": selected_model,
            "selection_changed": False,
            "models_refitted_on_holdout": False,
            "results": results,
        }

        # Save evaluation report
        self.write_json(
            self.reports_dir
            / "holdout_evaluation.json",
            evaluation,
        )

        # Create output files
        self.save_metrics_table(results)
        self.plot_roc_curves(
            y_test,
            probabilities,
        )
        self.plot_model_comparison(results)

        # Update workflow state
        state["evaluation_results"] = evaluation
        state["status"] = "evaluated"
        self.log(
            state,
            "Final hold-out evaluation completed."
        )

        return state