# Creates numerical and categorical preprocessing
# pipelines without fitting them before cross-validation.

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from .supervisor_agent import (
    BaseAgent,
    ARTIFACTS_DIR,
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_FEATURES,
)


class PreprocessingAgent(BaseAgent):
    # Builds the preprocessing pipeline

    def __init__(self, llm=None):
        super().__init__(
            name="Preprocessing Agent",
            skill_name="preprocessing",
            llm=llm,
        )

    @staticmethod
    def create_numeric_pipeline():
        # Process numerical features

        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ])

    @staticmethod
    def create_categorical_pipeline():
        # Process categorical features

        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ])

    def create_preprocessor(self):
        # Combine all preprocessing steps

        return ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    self.create_numeric_pipeline(),
                    NUMERIC_FEATURES,
                ),
                (
                    "categorical",
                    self.create_categorical_pipeline(),
                    CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",  # Drop unused columns
        )

    @staticmethod
    def validate_features(X_train):
        # Check training features

        columns = set(X_train.columns)

        # Check for forbidden features
        if columns & FORBIDDEN_FEATURES:
            raise ValueError("Target leakage detected.")

        # Check expected features only
        if columns != set(FEATURES):
            raise ValueError("Unexpected features detected.")

        # Check duplicate columns
        if not X_train.columns.is_unique:
            raise ValueError("Duplicate feature names detected.")

    def run(self, state):
        # Create preprocessing setup

        self.log(
            state,
            "Constructing preprocessing pipeline."
        )

        # Validate input features
        self.validate_features(state["X_train"])

        # Preprocessing configuration
        summary = {
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,

            "numeric_imputation": "median",
            "categorical_imputation": "most_frequent",

            "numeric_scaling": "StandardScaler",
            "categorical_encoding": "OneHotEncoder",

            "unknown_categories": "ignore",
            "pipeline_fitted": False,

            "fit_scope": "training folds only during CV",
        }

        # Approve preprocessing strategy
        self.consult_skill(
            state,
            task="Approve preprocessing strategy.",
            context=summary,
        )

        # Create pipeline without fitting
        state["preprocessor"] = self.create_preprocessor()

        # Save preprocessing summary
        self.write_json(
            ARTIFACTS_DIR
            / "reports"
            / "preprocessing_summary.json",
            summary,
        )

        self.log(
            state,
            "Unfitted preprocessing pipeline created."
        )

        return state