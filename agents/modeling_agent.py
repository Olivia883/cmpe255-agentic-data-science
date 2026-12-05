# Develops machine learning models using stratified
# cross-validation and leakage-safe preprocessing.

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)

from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
    RANDOM_STATE,
    CV_FOLDS,
)

class ModelingAgent(BaseAgent):
    # Trains and evaluates models

    def __init__(self, llm=None):
        super().__init__(
            name="Modeling Agent",
            skill_name="model-training",
            llm=llm,
        )

    @staticmethod
    def create_models():
        # Define models

        return {
            "dummy_baseline": DummyClassifier(
                strategy="most_frequent"
            ),

            "logistic_regression": LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),

            "random_forest": RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        }

    def create_pipelines(self, preprocessor):
        # Build pipelines

        return {
            name: Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", model),
            ])
            for name, model in self.create_models().items()
        }

    @staticmethod
    def create_cross_validator():
        # Create CV splitter

        return StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

    @staticmethod
    def create_scoring():
        # Define metrics

        return {
            "accuracy": "accuracy",

            "precision": make_scorer(
                precision_score,
                zero_division=0,
            ),

            "recall": make_scorer(
                recall_score,
                zero_division=0,
            ),

            "f1": make_scorer(
                f1_score,
                zero_division=0,
            ),

            "roc_auc": "roc_auc",
        }

    def evaluate_cross_validation(
        self,
        pipeline,
        X_train,
        y_train,
    ):
        # Run cross-validation

        scores = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=self.create_cross_validator(),
            scoring=self.create_scoring(),
            return_train_score=False,
            error_score="raise",
            n_jobs=1,
        )

        results = {}

        for metric in self.create_scoring():
            values = scores[f"test_{metric}"]

            # Validate scores
            if not np.isfinite(values).all():
                raise ValueError(
                    "Invalid CV metric detected."
                )

            # Save metric results
            results[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "fold_scores": [
                    float(value) for value in values
                ],
            }

        return results

    @staticmethod
    def select_best_model(cv_results):
        # Select best F1 model

        candidates = [
            name for name in cv_results
            if name != "dummy_baseline"
        ]

        return sorted(
            candidates,
            key=lambda name: (
                -cv_results[name]["f1"]["mean"],
                name,
            ),
        )[0]

    @staticmethod
    def save_cv_table(cv_results):
        # Save CV table

        rows = []
        for name, metrics in cv_results.items():
            row = {"model": name}

            for metric, values in metrics.items():
                row[f"{metric}_mean"] = values["mean"]
                row[f"{metric}_std"] = values["std"]

            rows.append(row)

        output_dir = ARTIFACTS_DIR / "reports"
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(rows).to_csv(
            output_dir / "cross_validation_results.csv",
            index=False,
        )

    def run(self, state):
        # Train models

        self.log(
            state,
            "Starting model development."
        )

        X_train = state["X_train"]
        y_train = state["y_train"]

        # Create pipelines
        pipelines = self.create_pipelines(
            state["preprocessor"]
        )

        # Review training plan
        self.consult_skill(
            state,
            task="Approve model training protocol.",
            context={
                "models": list(pipelines),
                "cv_folds": CV_FOLDS,
                "stratified": True,
                "selection_metric": "f1",
                "metrics": list(self.create_scoring()),
                "holdout_access": False,
            },
        )

        cv_results = {}

        for name, pipeline in pipelines.items():

            # Evaluate model
            self.log(
                state,
                f"Cross-validating {name}."
            )

            cv_results[name] = (
                self.evaluate_cross_validation(
                    pipeline,
                    X_train,
                    y_train,
                )
            )

            self.log(
                state,
                f"{name} mean CV F1: "
                f"{cv_results[name]['f1']['mean']:.4f}"
            )

        # Pick best model
        selected_model = self.select_best_model(
            cv_results
        )

        # Train final models
        fitted_models = {}

        for name in ["dummy_baseline", selected_model]:
            model = clone(pipelines[name])
            model.fit(X_train, y_train)
            fitted_models[name] = model

        # Store results
        state["pipelines"] = pipelines
        state["cv_results"] = cv_results
        state["selected_model"] = selected_model
        state["fitted_models"] = fitted_models

        self.save_cv_table(cv_results)

        # Save CV results
        self.write_json(
            ARTIFACTS_DIR
            / "reports"
            / "cross_validation_results.json",
            cv_results,
        )

        # Save selection results
        self.write_json(
            ARTIFACTS_DIR
            / "reports"
            / "model_selection.json",
            {
                "selected_model": selected_model,
                "selection_metric": "f1",

                "selected_cv_f1": cv_results[
                    selected_model
                ]["f1"]["mean"],

                "baseline_cv_f1": cv_results[
                    "dummy_baseline"
                ]["f1"]["mean"],

                "selection_scope": "training_only",
                "holdout_used": False,
            },
        )

        self.log(
            state,
            f"Selected model: {selected_model}."
        )

        return state