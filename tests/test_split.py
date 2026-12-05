# Tests for dataset splitting & cross-validation

import math
import numpy as np
import pandas as pd
import pytest

from agents.data_loader_agent import DataLoaderAgent
from agents.modeling_agent import ModelingAgent
from agents.validation_agent import ValidationAgent

from agents.supervisor_agent import (
    FEATURES,
    TARGET,
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
)

# ============================================================
# TEST DATA
# ============================================================

# Create a fake dataset with 100 passengers.
@pytest.fixture
def sample_dataset():
    rng = np.random.default_rng(RANDOM_STATE)

    dataset = pd.DataFrame({
        "age": rng.integers(18, 80, size=100),
        "sibsp": rng.integers(0, 4, size=100),
        "parch": rng.integers(0, 3, size=100),
        "fare": rng.uniform(5, 100, size=100),

        "pclass": rng.choice(
            [1, 2, 3],
            size=100,
        ),

        "sex": rng.choice(
            ["male", "female"],
            size=100,
        ),

        "embarked": rng.choice(
            ["S", "C", "Q"],
            size=100,
        ),

        # Create 60 non-survivors and 40 survivors.
        TARGET: [0] * 60 + [1] * 40,
    })

    return dataset

# Run the data loading agent with fake data.
@pytest.fixture
def split_state(
    sample_dataset,
    monkeypatch,
    tmp_path,
):

    import agents.supervisor_agent as supervisor
    import agents.data_loader_agent as data_loader

    # Keep test artifacts separate.
    monkeypatch.setattr(
        supervisor,
        "ARTIFACTS_DIR",
        tmp_path,
    )

    monkeypatch.setattr(
        data_loader,
        "ARTIFACTS_DIR",
        tmp_path,
    )

    agent = DataLoaderAgent()

    # Use fake data instead of the real dataset.
    monkeypatch.setattr(
        agent,
        "load_dataset",
        lambda: sample_dataset.copy(),
    )

    state = {
        "run_id": "test-run",
        "execution_log": [],
        "agent_decisions": [],
    }

    return agent.run(state)


# ============================================================
# DATASET VALIDATION TESTS
# ============================================================

# Test that the dataset contains valid features.
def test_valid_dataset(sample_dataset):
    DataLoaderAgent.validate_dataset(
        sample_dataset
    )

    assert set(FEATURES).issubset(
        sample_dataset.columns
    )


# Test that a missing feature is rejected.
def test_missing_feature(sample_dataset):
    dataset = sample_dataset.drop(
        columns=["age"]
    )

    with pytest.raises(ValueError):
        DataLoaderAgent.validate_dataset(dataset)


# Test that missing target values are rejected.
def test_missing_target(sample_dataset):
    dataset = sample_dataset.copy()

    dataset[TARGET] = dataset[TARGET].astype(float)
    dataset.loc[0, TARGET] = np.nan

    with pytest.raises(ValueError):
        DataLoaderAgent.validate_dataset(dataset)


# Test that invalid target labels are rejected.
def test_invalid_target(sample_dataset):
    dataset = sample_dataset.copy()

    dataset.loc[0, TARGET] = 5

    with pytest.raises(ValueError):
        DataLoaderAgent.validate_dataset(dataset)


# Test that duplicate row indices are rejected.
def test_duplicate_indices(sample_dataset):
    dataset = sample_dataset.copy()

    dataset.index = [0] * len(dataset)

    with pytest.raises(ValueError):
        DataLoaderAgent.validate_dataset(dataset)

# ============================================================
# TRAINING AND HOLD-OUT SPLIT TESTS
# ============================================================

# Test that training contains 80% of the rows.
def test_training_size(split_state):
    X_train = split_state["X_train"]

    assert len(X_train) == 80

# Test that hold-out contains 20% of the rows.
def test_holdout_size(split_state):
    test_indices = split_state["test_indices"]
    assert len(test_indices) == 20

# Test that training and hold-out rows do not overlap.
def test_split_overlap(split_state):
    train_indices = set(
        split_state["train_indices"]
    )

    test_indices = set(
        split_state["test_indices"]
    )

    assert train_indices.isdisjoint(test_indices)

# Test that every row belongs to one split.
def test_complete_split(
    split_state,
    sample_dataset,
):

    train_indices = set(
        split_state["train_indices"]
    )

    test_indices = set(
        split_state["test_indices"]
    )

    all_indices = train_indices | test_indices
    assert all_indices == set(sample_dataset.index)

# Test that class proportions remain similar.
def test_stratified_split(
    split_state,
    sample_dataset,
):

    y_train = split_state["y_train"]

    # Use fake hold-out labels for testing.
    y_test = sample_dataset.loc[
        split_state["test_indices"],
        TARGET,
    ]

    original_rate = sample_dataset[TARGET].mean()
    training_rate = y_train.mean()
    testing_rate = y_test.mean()

    # Check that class proportions remain similar.
    assert abs(training_rate - original_rate) <= 0.02
    assert abs(testing_rate - original_rate) <= 0.02

    # Both datasets must contain both classes.
    assert y_train.nunique() == 2
    assert y_test.nunique() == 2

# Test that the split settings are correct.
def test_split_configuration(split_state):
    summary = split_state["split_summary"]
    assert summary["random_state"] == RANDOM_STATE
    assert summary["test_size"] == TEST_SIZE
    assert summary["stratified"] is True
    assert summary["stratification_verified"] is True

    # Calculate the expected hold-out size.
    expected_size = math.ceil(
        summary["total_rows"] * TEST_SIZE
    )

    assert summary["holdout_rows"] == expected_size
    assert ValidationAgent.check_split_configuration(
        split_state
    )

# Test that the same seed creates the same split.
def test_split_reproducibility(
    split_state,
    sample_dataset,
    monkeypatch,
):

    agent = DataLoaderAgent()

    # Load the same fake dataset again.
    monkeypatch.setattr(
        agent,
        "load_dataset",
        lambda: sample_dataset.copy(),
    )

    second_state = agent.run({
        "run_id": "reproducibility-test",
        "execution_log": [],
        "agent_decisions": [],
    })

    # Compare training indices.
    assert (
        split_state["train_indices"]
        == second_state["train_indices"]
    )

    # Compare hold-out indices.
    assert (
        split_state["test_indices"]
        == second_state["test_indices"]
    )

# Test that training features and labels match.
def test_training_alignment(split_state):
    X_train = split_state["X_train"]
    y_train = split_state["y_train"]

    assert len(X_train) == len(y_train)
    assert X_train.index.equals(y_train.index)
    assert ValidationAgent.check_training_alignment(
        split_state
    )

# ============================================================
# DATA LEAKAGE TESTS
# ============================================================

# Test that the target is not an input feature.
def test_target_not_in_features(split_state):
    X_train = split_state["X_train"]
    assert TARGET not in X_train.columns
    assert set(X_train.columns) == set(FEATURES)

# Test that hold-out data is not shared.
def test_holdout_not_in_state(split_state):
    assert "X_test" not in split_state
    assert "y_test" not in split_state
    assert "X_holdout" not in split_state
    assert "y_holdout" not in split_state
    assert ValidationAgent.check_holdout_isolation(
        split_state
    )

# ============================================================
# DATASET FINGERPRINT TESTS
# ============================================================

# Test that the dataset fingerprint is reproducible.
def test_dataset_fingerprint(sample_dataset):
    first_hash = DataLoaderAgent.fingerprint(
        sample_dataset
    )

    second_hash = DataLoaderAgent.fingerprint(
        sample_dataset.copy()
    )

    assert first_hash == second_hash

    # A SHA-256 fingerprint has 64 characters.
    assert len(first_hash) == 64

# Test that changed data creates a different hash.
def test_changed_dataset_fingerprint(sample_dataset):
    original_hash = DataLoaderAgent.fingerprint(
        sample_dataset
    )

    changed_dataset = sample_dataset.copy()

    # Change one passenger's age.
    changed_dataset.loc[0, "age"] = 999
    changed_hash = DataLoaderAgent.fingerprint(
        changed_dataset
    )

    assert original_hash != changed_hash

# ============================================================
# CROSS-VALIDATION TESTS
# ============================================================

# Test that cross-validation uses five folds.
def test_cross_validation_configuration():
    agent = ModelingAgent()
    cv = agent.create_cross_validator()
    assert cv.n_splits == CV_FOLDS
    assert cv.shuffle is True
    assert cv.random_state == RANDOM_STATE

# Test that cross-validation folds do not overlap.
def test_cross_validation_overlap(split_state):
    X_train = split_state["X_train"]
    y_train = split_state["y_train"]
    agent = ModelingAgent()
    cv = agent.create_cross_validator()

    for train_indices, val_indices in cv.split(
        X_train,
        y_train,
    ):

        assert set(train_indices).isdisjoint(
            val_indices
        )

# Test that each fold preserves class proportions.
def test_cross_validation_stratification(split_state):
    X_train = split_state["X_train"]
    y_train = split_state["y_train"]
    agent = ModelingAgent()
    cv = agent.create_cross_validator()

    # Get the original survival rate.
    original_rate = y_train.mean()

    for train_indices, val_indices in cv.split(
        X_train,
        y_train,
    ):

        train_labels = y_train.iloc[train_indices]
        val_labels = y_train.iloc[val_indices]

        # Both folds must contain both classes.
        assert train_labels.nunique() == 2
        assert val_labels.nunique() == 2

        # Calculate the expected survivor count.
        expected_count = original_rate * len(val_labels)

        # Count the actual survivors.
        actual_count = val_labels.sum()

        # Allow normal rounding in small folds.
        assert abs(actual_count - expected_count) < 1

# Test that every training row is validated once.
def test_cross_validation_coverage(split_state):
    X_train = split_state["X_train"]
    y_train = split_state["y_train"]
    agent = ModelingAgent()
    cv = agent.create_cross_validator()
    validation_rows = []

    for _, val_indices in cv.split(
        X_train,
        y_train,
    ):

        # Record the validation row indices.
        validation_rows.extend(
            val_indices.tolist()
        )

    # Every row must appear exactly once.
    assert sorted(validation_rows) == list(
        range(len(X_train))
    )

# Test the Validation Agent's fold checks.
def test_validation_agent_cv_check(split_state):
    assert ValidationAgent.check_cv_folds(
        split_state
    )