# Loads and validates the Titanic dataset.
# Creates a reproducible stratified train-test split.
# Protects the reserved hold-out dataset.

import hashlib
from pathlib import Path
import pandas as pd
import sns
from sklearn.model_selection import train_test_split
from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
    FEATURES,
    FORBIDDEN_FEATURES,
    TARGET,
    RANDOM_STATE,
    TEST_SIZE,
)

class DataLoaderAgent(BaseAgent):
    # Loads and splits the dataset

    def __init__(self, llm=None):
        super().__init__(
            name="Data Loading Agent",
            skill_name="data-loading",
            llm=llm,
        )

        # Store hold-out data securely
        self._holdout = None
        self._holdout_released = False

    @staticmethod
    def load_dataset():
        # Find the project directory.
        project_root = Path(__file__).resolve().parents[1]

        # Find the local Titanic dataset.
        dataset_path = (
            project_root / "data" / "titanic.csv"
        )

        # Check that the dataset exists.
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Titanic dataset not found: {dataset_path}"
            )

        # Load the dataset from the local CSV file.
        dataset = pd.read_csv(dataset_path)

        # Check that the dataset is not empty.
        if dataset.empty:raise ValueError("Dataset is empty.")

        return dataset.reset_index(drop=True)

    @staticmethod
    def validate_dataset(dataset):
        # Validate dataset structure

        required_columns = set(
            FEATURES + [TARGET]
        )

        missing = (
            required_columns
            - set(dataset.columns)
        )

        # Check required columns
        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

        # Check target values
        if dataset[TARGET].isna().any():
            raise ValueError(
                "Target contains missing values."
            )

        # Verify binary target
        if set(dataset[TARGET].unique()) != {0, 1}:
            raise ValueError(
                "Expected binary target values."
            )

        # Check forbidden features
        if set(FEATURES) & FORBIDDEN_FEATURES:
            raise ValueError(
                "Forbidden feature detected."
            )

        # Check unique indices
        if not dataset.index.is_unique:
            raise ValueError(
                "Dataset indices must be unique."
            )

    @staticmethod
    def fingerprint(dataset):
        # Create dataset hash

        content = dataset.to_csv(
            index=False
        )

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    def release_holdout(
        self,
        validation_report,
    ):
        # Release hold-out after validation
        if validation_report.get(
            "verdict"
        ) != "GO":
            raise PermissionError(
                "Hold-out access denied."
            )

        # Allow one-time access only
        if self._holdout_released:
            raise RuntimeError(
                "Hold-out already released."
            )

        if self._holdout is None:
            raise RuntimeError(
                "Hold-out is unavailable."
            )

        self._holdout_released = True

        holdout = self._holdout
        self._holdout = None

        return holdout

    def run(self, state):
        # Load and split dataset

        if (
            self._holdout is not None
            or self._holdout_released
        ):
            raise RuntimeError(
                "Dataset has already been split."
            )

        self.log(
            state,
            "Loading Titanic dataset."
        )

        dataset = self.load_dataset()

        # Validate dataset
        self.validate_dataset(dataset)

        # Verify the selected model features.
        selected_features = list(FEATURES)

        forbidden_overlap = sorted(
            set(selected_features) & set(FORBIDDEN_FEATURES)
        )

        if forbidden_overlap:
            raise ValueError(
                f"Forbidden model features: {forbidden_overlap}"
            )

        if TARGET in selected_features:
            raise ValueError(
                "Target variable cannot be a model feature."
            )

        # Identify columns excluded from model inputs.
        excluded_columns = [
            column
            for column in dataset.columns
            if column not in selected_features
               and column != TARGET
        ]

        # Review dataset setup.
        self.consult_skill(
            state,
            task=(
                "Review the proposed Titanic dataset loading "
                "and stratified splitting configuration. "
                "Only selected_model_features will be used "
                "as model inputs. The target column and "
                "excluded columns are not model inputs. "
                "Review the supplied evidence against the skill "
                "requirements and identify any actual violations."
            ),
            context={
                "dataset": "Titanic",
                "dataset_rows": int(len(dataset)),
                "dataset_columns": int(len(dataset.columns)),
                "selected_model_features": selected_features,
                "target_column": TARGET,
                "excluded_model_columns": excluded_columns,
                "forbidden_model_features": sorted(
                    FORBIDDEN_FEATURES
                ),

                "forbidden_feature_overlap": forbidden_overlap,
                "target_in_model_features": (
                    TARGET in selected_features
                ),

                "dataset_validation_passed": True,
                "stratified": True,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
            },
        )

        X = dataset[FEATURES].copy()
        y = dataset[TARGET].astype(int).copy()

        # Create train and hold-out sets
        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=y,
            )
        )

        train_indices = set(X_train.index)
        test_indices = set(X_test.index)

        # Check overlap
        if train_indices & test_indices:
            raise RuntimeError(
                "Split overlap detected."
            )

        # Check dataset coverage
        if (
            train_indices | test_indices
            != set(dataset.index)
        ):
            raise RuntimeError(
                "Split does not cover dataset."
            )

        # Ensure both classes exist
        if (
            y_train.nunique() != 2
            or y_test.nunique() != 2
        ):
            raise RuntimeError(
                "Both classes must exist in each split."
            )

        # Verify stratification
        overall_rate = float(y.mean())
        training_rate = float(y_train.mean())
        holdout_rate = float(y_test.mean())

        stratification_verified = (
            abs(
                training_rate
                - overall_rate
            ) <= 0.02
            and abs(
                holdout_rate
                - overall_rate
            ) <= 0.02
        )

        if not stratification_verified:
            raise RuntimeError(
                "Stratification check failed."
            )

        # Store hold-out outside workflow state
        self._holdout = (
            X_test.copy(),
            y_test.copy(),
        )

        # Save training data
        state["X_train"] = X_train
        state["y_train"] = y_train
        state["train_indices"] = sorted(
            int(i) for i in train_indices
        )

        state["test_indices"] = sorted(
            int(i) for i in test_indices
        )

        # Dataset summary
        summary = {
            "dataset": "Titanic",
            "source": (
                "https://github.com/mwaskom/seaborn-data"
                "/blob/master/titanic.csv"
            ),

            "local_path": "data/titanic.csv",
            "loading_method": "Local CSV",
            "dataset_sha256": (
                self.fingerprint(dataset)
            ),

            "total_rows": int(len(dataset)),
            "training_rows": int(len(X_train)),
            "holdout_rows": int(len(X_test)),

            "features": FEATURES,
            "target": TARGET,

            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,

            "stratified": True,
            "stratification_verified":stratification_verified,

            "training_class_distribution": {
                str(label): float(value)
                for label, value in
                y_train.value_counts(
                    normalize=True
                ).items()
            },

            "overlapping_indices": 0,
        }

        state["split_summary"] = summary

        # Save dataset summary
        self.write_json(
            ARTIFACTS_DIR
            / "reports"
            / "dataset_summary.json",
            summary,
        )

        # Save split indices
        self.write_json(
            ARTIFACTS_DIR
            / "reports"
            / "split_indices.json",
            {
                "training":
                    state["train_indices"],
                "holdout":
                    state["test_indices"],
            },
        )

        self.log(
            state,
            f"Training rows: {len(X_train)}; "
            f"hold-out rows: {len(X_test)}."
        )

        return state