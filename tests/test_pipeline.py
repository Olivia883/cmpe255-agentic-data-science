# Tests for preprocessing & machine learning pipelines

import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from agents.preprocessing_agent import PreprocessingAgent
from agents.modeling_agent import ModelingAgent
from agents.validation_agent import ValidationAgent
from agents.supervisor_agent import (
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    METRICS,
    CV_FOLDS,
)

# Create fake passenger data for testing.
@pytest.fixture
def sample_data():
    X = pd.DataFrame({
        "age": [22, 38, np.nan, 35, 28, 40, 19, 50],
        "sibsp": [1, 1, 0, 1, 0, 0, 1, 0],
        "parch": [0, 0, 0, 0, 1, 0, 0, 1],
        "fare": [7.25, 71.28, 7.92, 53.10,
                 15.50, 30.00, 10.50, 80.00],
        "pclass": [3, 1, 3, 1, 2, 2, 3, 1],
        "sex": [
            "male", "female", "female", "female",
            "male", "male", "female", "male",
        ],
        "embarked": [
            "S", "C", "S", "S",
            "Q", "S", np.nan, "C",
        ],
    })

    y = pd.Series([
        0, 1, 1, 1, 0, 0, 1, 0,
    ])

    return X, y

# Test that numerical preprocessing uses a pipeline.
def test_numeric_pipeline():
    agent = PreprocessingAgent()
    pipeline = agent.create_numeric_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert isinstance(
        pipeline.named_steps["imputer"],
        SimpleImputer,
    )

    assert isinstance(
        pipeline.named_steps["scaler"],
        StandardScaler,
    )

    assert (
        pipeline.named_steps["imputer"].strategy
        == "median"
    )

# Test that categorical preprocessing uses a pipeline.
def test_categorical_pipeline():
    agent = PreprocessingAgent()
    pipeline = agent.create_categorical_pipeline()
    assert isinstance(pipeline, Pipeline)

    assert isinstance(
        pipeline.named_steps["imputer"],
        SimpleImputer,
    )

    assert isinstance(
        pipeline.named_steps["encoder"],
        OneHotEncoder,
    )

    assert (
        pipeline.named_steps["imputer"].strategy
        == "most_frequent"
    )

    assert (
        pipeline.named_steps["encoder"].handle_unknown
        == "ignore"
    )

# Test that preprocessing combines both feature types.
def test_column_transformer():
    agent = PreprocessingAgent()
    preprocessor = agent.create_preprocessor()

    assert isinstance(
        preprocessor,
        ColumnTransformer,
    )

    assert preprocessor.remainder == "drop"

    transformers = {
        name: columns
        for name, _, columns
        in preprocessor.transformers
    }

    assert (
        transformers["numeric"]
        == NUMERIC_FEATURES
    )

    assert (
        transformers["categorical"]
        == CATEGORICAL_FEATURES
    )

# Test that preprocessing starts unfitted.
def test_unfitted_preprocessor():
    agent = PreprocessingAgent()
    preprocessor = agent.create_preprocessor()

    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)


# Test that missing values are handled.
def test_missing_value_handling(sample_data):
    X, y = sample_data
    agent = PreprocessingAgent()
    preprocessor = agent.create_preprocessor()
    transformed = preprocessor.fit_transform(X, y)

    assert not np.isnan(transformed).any()
    assert np.isfinite(transformed).all()

# Test that unseen categories do not cause errors.
def test_unknown_categories(sample_data):
    X, y = sample_data
    agent = PreprocessingAgent()
    preprocessor = agent.create_preprocessor()

    # Fit using fake training data.
    preprocessor.fit(X, y)
    new_data = X.iloc[[0]].copy()
    new_data["embarked"] = "UNKNOWN"
    transformed = preprocessor.transform(new_data)

    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()

# Test that all approved features are accepted.
def test_valid_features(sample_data):
    X, _ = sample_data
    PreprocessingAgent.validate_features(X)
    assert set(X.columns) == set(FEATURES)

# Test that preprocessing rejects target leakage.
def test_invalid_features(sample_data):
    X, _ = sample_data
    X["survived"] = 1

    with pytest.raises(ValueError):
        PreprocessingAgent.validate_features(X)

# Test that all required models exist.
def test_required_models():
    agent = ModelingAgent()
    models = agent.create_models()
    expected_models = {
        "dummy_baseline",
        "logistic_regression",
        "random_forest",
    }

    assert set(models) == expected_models

# Test that the baseline is configured correctly.
def test_baseline_model():
    agent = ModelingAgent()
    models = agent.create_models()
    baseline = models["dummy_baseline"]
    assert isinstance(
        baseline,
        DummyClassifier,
    )

    assert baseline.strategy == "most_frequent"

# Test that every model uses a complete pipeline.
def test_model_pipelines():
    preprocessing = PreprocessingAgent()
    modeling = ModelingAgent()
    preprocessor = preprocessing.create_preprocessor()
    pipelines = modeling.create_pipelines(
        preprocessor
    )

    for pipeline in pipelines.values():
        assert isinstance(pipeline, Pipeline)
        assert "preprocessor" in pipeline.named_steps
        assert "classifier" in pipeline.named_steps

    assert ValidationAgent.check_pipelines(
        pipelines
    )

# Test that models use separate preprocessors.
def test_independent_preprocessors():
    preprocessing = PreprocessingAgent()
    modeling = ModelingAgent()
    preprocessor = preprocessing.create_preprocessor()
    pipelines = modeling.create_pipelines(
        preprocessor
    )

    preprocessors = [
        pipeline.named_steps["preprocessor"]
        for pipeline in pipelines.values()
    ]

    assert len({
        id(item) for item in preprocessors
    }) == len(preprocessors)

    assert all(
        item is not preprocessor
        for item in preprocessors
    )

# Test that fitting a model leaves the original
# preprocessor unfitted.
def test_original_preprocessor_not_fitted(sample_data):
    X, y = sample_data

    preprocessing = PreprocessingAgent()
    modeling = ModelingAgent()
    preprocessor = preprocessing.create_preprocessor()
    pipelines = modeling.create_pipelines(
        preprocessor
    )

    model = clone(
        pipelines["logistic_regression"]
    )

    model.fit(X, y)

    check_is_fitted(
        model.named_steps["classifier"]
    )

    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)

# Test that imputation uses training values only.
def test_training_only_imputation(sample_data):
    X, y = sample_data
    preprocessing = PreprocessingAgent()
    preprocessor = preprocessing.create_preprocessor()
    preprocessor.fit(X, y)
    imputer = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    original_statistics = imputer.statistics_.copy()

    # Create fake evaluation data with different values.
    new_data = X.iloc[[0]].copy()
    new_data["age"] = 999
    preprocessor.transform(new_data)

    # Transforming data must not change fitted values.
    np.testing.assert_array_equal(
        original_statistics,
        imputer.statistics_,
    )

    expected_medians = (
        X[NUMERIC_FEATURES].median().to_numpy()
    )

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians,
    )

# Test that all required metrics are included.
def test_evaluation_metrics():
    agent = ModelingAgent()
    scoring = agent.create_scoring()
    assert set(scoring) == set(METRICS)

# Test that cross-validation records every metric.
def test_cross_validation_results(sample_data):
    X, y = sample_data

    # Add more fake rows for five-fold validation.
    X = pd.concat([X, X], ignore_index=True)
    y = pd.concat([y, y], ignore_index=True)

    preprocessing = PreprocessingAgent()
    modeling = ModelingAgent()
    preprocessor = preprocessing.create_preprocessor()
    pipelines = modeling.create_pipelines(
        preprocessor
    )

    results = modeling.evaluate_cross_validation(
        pipelines["logistic_regression"],
        X,
        y,
    )

    assert set(results) == set(METRICS)

    for metric in METRICS:
        values = results[metric]
        assert len(values["fold_scores"]) == CV_FOLDS
        assert 0 <= values["mean"] <= 1
        assert values["std"] >= 0
        assert np.isclose(
            values["mean"],
            np.mean(values["fold_scores"]),
        )

# Test that model selection uses F1-score.
def test_model_selection():

    # These are fake scores for testing.
    results = {
        "dummy_baseline": {
            "f1": {"mean": 0.30},
        },

        "logistic_regression": {
            "f1": {"mean": 0.75},
            "accuracy": {"mean": 0.90},
        },

        "random_forest": {
            "f1": {"mean": 0.80},
            "accuracy": {"mean": 0.85},
        },
    }

    selected = ModelingAgent.select_best_model(
        results
    )

    assert selected == "random_forest"

# Test that ties are resolved consistently.
def test_model_selection_tie():
    results = {
        "dummy_baseline": {
            "f1": {"mean": 0.30},
        },

        "logistic_regression": {
            "f1": {"mean": 0.80},
        },

        "random_forest": {
            "f1": {"mean": 0.80},
        },
    }

    selected = ModelingAgent.select_best_model(
        results
    )

    assert selected == "logistic_regression"

# Test that the baseline remains a comparison model.
def test_baseline_not_selected_as_candidate():

    results = {
        "dummy_baseline": {
            "f1": {"mean": 0.90},
        },

        "logistic_regression": {
            "f1": {"mean": 0.75},
        },

        "random_forest": {
            "f1": {"mean": 0.70},
        },
    }

    selected = ModelingAgent.select_best_model(
        results
    )

    assert selected == "logistic_regression"