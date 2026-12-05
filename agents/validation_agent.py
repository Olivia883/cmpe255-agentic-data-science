# Performs independent checks for data leakage,
# reward hacking and invalid evaluation practices.

import math
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
    FEATURES,
    FORBIDDEN_FEATURES,
    RANDOM_STATE,
    CV_FOLDS,
    TEST_SIZE,
    METRICS,
)

class ValidationAgent(BaseAgent):
    def __init__(self, llm=None):
        super().__init__(
            name="Validation Agent",
            skill_name="leakage-detection",
            llm=llm,
        )

    # ============================================================
    # FEATURE VALIDATION
    # ============================================================
    @staticmethod
    def check_features(columns):
        # Verify that only approved features are used.
        columns = list(columns)

        return (
            len(columns) == len(FEATURES)
            and set(columns) == set(FEATURES)
            and not set(columns) & FORBIDDEN_FEATURES
        )

    # ============================================================
    # DATASET SPLIT VALIDATION
    # ============================================================
    @staticmethod
    def check_split_overlap(state):
        # Ensure training and hold-out rows do not overlap.
        return not bool(
            set(state["train_indices"])
            & set(state["test_indices"])
        )

    @staticmethod
    def check_split_configuration(state):
        # Verify training and hold-out split settings.
        summary = state["split_summary"]

        return (
            summary["stratified"] is True
            and summary["stratification_verified"] is True
            and summary["random_state"] == RANDOM_STATE
            and summary["test_size"] == TEST_SIZE

            # Check that the total row count matches.
            and summary["training_rows"]
            + summary["holdout_rows"]
            == summary["total_rows"]

            # Verify the expected hold-out size.
            and summary["holdout_rows"]
            == math.ceil(
                summary["total_rows"] * TEST_SIZE
            )

            # Verify the training row count.
            and len(state["train_indices"])
            == summary["training_rows"]

            # Verify the hold-out row count.
            and len(state["test_indices"])
            == summary["holdout_rows"]
        )

    @staticmethod
    def check_training_alignment(state):
        # Verify that training features and labels match.
        X_train = state["X_train"]
        y_train = state["y_train"]

        return (
            X_train.index.is_unique
            and X_train.index.equals(y_train.index)
            and set(X_train.index)
            == set(state["train_indices"])
        )

    # ============================================================
    # CROSS-VALIDATION CHECKS
    # ============================================================
    @staticmethod
    def check_cv_folds(state):
        # Verify that cross-validation folds are valid.
        X_train = state["X_train"]
        y_train = state["y_train"]

        # Create stratified cross-validation.
        cv = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        # Get the original survival rate.
        original_rate = float(y_train.mean())

        validation_rows = []

        for train_positions, val_positions in cv.split(
            X_train,
            y_train,
        ):

            # Ensure training and validation do not overlap.
            if not set(train_positions).isdisjoint(
                val_positions
            ):
                return False

            train_labels = y_train.iloc[train_positions]
            val_labels = y_train.iloc[val_positions]

            # Both folds must contain both classes.
            if train_labels.nunique() != 2:
                return False

            if val_labels.nunique() != 2:
                return False

            # Calculate the expected survivor count.
            expected_count = original_rate * len(val_labels)

            # Count the actual survivors.
            actual_count = val_labels.sum()

            # Allow normal rounding in small folds.
            if abs(actual_count - expected_count) >= 1:
                return False

            # Record validation row positions.
            validation_rows.extend(
                val_positions.tolist()
            )

        # Every training row must be validated once.
        if sorted(validation_rows) != list(
            range(len(X_train))
        ):
            return False

        return True

    # ============================================================
    # PIPELINE VALIDATION
    # ============================================================
    @staticmethod
    def check_pipelines(pipelines):
        # Verify the pipeline structure.
        if not pipelines:
            return False

        for pipeline in pipelines.values():

            # Each model must use a sklearn pipeline.
            if not isinstance(pipeline, Pipeline):
                return False

            # Check the required pipeline steps.
            if list(pipeline.named_steps) != [
                "preprocessor",
                "classifier",
            ]:
                return False

            preprocessor = pipeline.named_steps[
                "preprocessor"
            ]

            # Verify the preprocessor type.
            if not isinstance(
                preprocessor,
                ColumnTransformer,
            ):
                return False

            # Ensure unused columns are dropped.
            if preprocessor.remainder != "drop":
                return False

            configured_features = []

            for _, transformer, columns in (
                preprocessor.transformers
            ):

                # Each transformer must use a pipeline.
                if not isinstance(transformer, Pipeline):
                    return False

                configured_features.extend(columns)

            # Verify that only approved features are used.
            if not ValidationAgent.check_features(
                configured_features
            ):
                return False

        return True

    @staticmethod
    def check_unfitted_preprocessor(preprocessor):
        # Ensure the original preprocessor is unfitted.
        try:
            check_is_fitted(preprocessor)
            return False

        except NotFittedError:
            return True

    # ============================================================
    # BASELINE MODEL VALIDATION
    # ============================================================
    @staticmethod
    def check_baseline(pipelines):
        # Verify that a baseline model exists.
        baseline = pipelines.get("dummy_baseline")

        if baseline is None:
            return False

        classifier = baseline.named_steps.get(
            "classifier"
        )

        # Verify the baseline classifier and strategy.
        return (
            isinstance(classifier, DummyClassifier)
            and classifier.strategy == "most_frequent"
        )

    # ============================================================
    # EVALUATION METRIC VALIDATION
    # ============================================================
    @staticmethod
    def check_metrics(cv_results):
        # Verify that all required models are included.
        expected_models = {
            "dummy_baseline",
            "logistic_regression",
            "random_forest",
        }

        if set(cv_results) != expected_models:
            return False

        for metrics in cv_results.values():

            # Check that all required metrics exist.
            if not set(METRICS).issubset(metrics):
                return False

            for metric in METRICS:
                values = metrics[metric]
                scores = values.get("fold_scores", [])

                # Verify the number of fold scores.
                if len(scores) != CV_FOLDS:
                    return False

                # Ensure all scores are valid.
                if not all(
                    math.isfinite(score)
                    and 0 <= score <= 1
                    for score in scores
                ):
                    return False

                # Verify the mean calculation.
                if not np.isclose(
                    values["mean"],
                    np.mean(scores),
                ):
                    return False

                # Verify the standard deviation.
                if not np.isclose(
                    values["std"],
                    np.std(scores),
                ):
                    return False

        return True

    # ============================================================
    # MODEL SELECTION VALIDATION
    # ============================================================
    @staticmethod
    def check_model_selection(state):
        # Verify the selected model.
        results = state["cv_results"]

        candidates = [
            name for name in results
            if name != "dummy_baseline"
        ]

        if not candidates:
            return False

        # Select the model with the highest mean CV F1.
        # Use alphabetical order if scores are tied.
        expected = sorted(
            candidates,
            key=lambda name: (
                -results[name]["f1"]["mean"],
                name,
            ),
        )[0]

        return (
            state["selected_model"] == expected

            # Only the baseline and selected model are fitted.
            and set(state["fitted_models"])
            == {"dummy_baseline", expected}
        )

    @staticmethod
    def check_fitted_models(state):
        # Verify that the final models are fitted.
        models = state["fitted_models"]

        if not ValidationAgent.check_pipelines(models):
            return False

        for model in models.values():
            try:
                # Check the fitted preprocessor.
                check_is_fitted(
                    model.named_steps["preprocessor"]
                )

                # Check the fitted classifier.
                check_is_fitted(
                    model.named_steps["classifier"]
                )

            except NotFittedError:
                return False

        return True

    # ============================================================
    # HOLD-OUT DATA PROTECTION
    # ============================================================
    @staticmethod
    def check_holdout_isolation(state):
        # Hold-out data must not be available before evaluation.
        forbidden_keys = {
            "X_test",
            "y_test",
            "X_holdout",
            "y_holdout",
            "holdout_predictions",
            "evaluation_results",
        }

        return not bool(
            forbidden_keys & set(state)
        )

    # ============================================================
    # DATA LEAKAGE PROBES
    # ============================================================
    def run_leakage_probes(self):
        # Test whether forbidden features are rejected.
        probes = {}

        for feature in sorted(FORBIDDEN_FEATURES):
            probes[f"reject_{feature}"] = (
                not self.check_features(
                    FEATURES + [feature]
                )
            )

        # Test whether unknown features are rejected.
        probes["reject_unknown_feature"] = (
            not self.check_features(
                FEATURES + ["unknown_feature"]
            )
        )

        # Test whether duplicate features are rejected.
        probes["reject_duplicate_feature"] = (
            not self.check_features(
                FEATURES + [FEATURES[0]]
            )
        )

        return probes

    # ============================================================
    # MAIN VALIDATION WORKFLOW
    # ============================================================
    def run(self, state):
        # Start the independent validation audit.
        self.log(
            state,
            "Starting independent validation audit."
        )

        # Run all required validation checks.
        checks = {
            "approved_features": self.check_features(
                state["X_train"].columns
            ),

            "no_split_overlap": self.check_split_overlap(
                state
            ),

            "split_configuration": (
                self.check_split_configuration(state)
            ),

            "training_alignment": (
                self.check_training_alignment(state)
            ),

            "stratified_cv_folds": (
                self.check_cv_folds(state)
            ),

            "pipeline_integrity": self.check_pipelines(
                state["pipelines"]
            ),

            "unfitted_original_preprocessor": (
                self.check_unfitted_preprocessor(
                    state["preprocessor"]
                )
            ),

            "baseline_included": self.check_baseline(
                state["pipelines"]
            ),

            "all_metrics_reported": self.check_metrics(
                state["cv_results"]
            ),

            "model_selection_integrity": (
                self.check_model_selection(state)
            ),

            "final_models_fitted": (
                self.check_fitted_models(state)
            ),

            "holdout_isolation": (
                self.check_holdout_isolation(state)
            ),

            "training_only_eda": (
                state["eda_summary"]["dataset_scope"]
                == "training_only"
            ),
        }

        # Convert NumPy booleans to Python booleans.
        checks = {
            name: bool(value)
            for name, value in checks.items()
        }

        # Run additional leakage probes.
        probes = self.run_leakage_probes()

        # Identify failed validation checks.
        failed_checks = [
            name for name, passed in checks.items()
            if not passed
        ]

        # Identify failed leakage probes.
        failed_probes = [
            name for name, passed in probes.items()
            if not passed
        ]

        # All checks and probes must pass.
        passed = not failed_checks and not failed_probes

        # Create the validation report.
        report = {
            "verdict": "GO" if passed else "STOP",
            "checks": checks,
            "leakage_probes": probes,
            "failed_checks": failed_checks,
            "failed_probes": failed_probes,
            "total_checks": len(checks) + len(probes),
            "passed_checks": (
                sum(checks.values())
                + sum(probes.values())
            ),
        }

        # The LLM cannot override failed Python checks.
        if passed:
            try:
                self.consult_skill(
                    state,
                    task="Review the validation audit.",
                    context=report,
                )

            except RuntimeError as error:
                report["verdict"] = "STOP"
                report["agent_rejection"] = str(error)

        # Store validation results in the workflow.
        state["validation_report"] = report

        # Stop evaluation if validation fails.
        if report["verdict"] != "GO":
            state["status"] = "validation_failed"

        # Save the validation report.
        self.write_json(
            ARTIFACTS_DIR
            / "reports"
            / "validation_report.json",
            report,
        )

        # Record the final validation decision.
        self.log(
            state,
            f"Validation verdict: {report['verdict']}"
        )

        return state