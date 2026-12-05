# Tests for data leakage and reward hacking prevention.

import pytest
from agents.supervisor_agent import (
    FEATURES,
    FORBIDDEN_FEATURES,
    SupervisorAgent,
)

from agents.validation_agent import ValidationAgent
from agents.data_loader_agent import DataLoaderAgent

# Test that approved features are accepted.
def test_approved_features():
    assert ValidationAgent.check_features(FEATURES)

# Test that forbidden features are rejected.
@pytest.mark.parametrize(
    "feature",
    sorted(FORBIDDEN_FEATURES),
)
def test_forbidden_features(feature):

    columns = FEATURES + [feature]
    assert not ValidationAgent.check_features(columns)

# Test that the target cannot be an input feature.
def test_target_leakage():
    columns = FEATURES + ["survived"]
    assert not ValidationAgent.check_features(columns)

# Test that the alive column is rejected.
def test_alive_column_leakage():
    columns = FEATURES + ["alive"]
    assert not ValidationAgent.check_features(columns)

# Test that unknown features are rejected.
def test_unknown_feature():
    columns = FEATURES + ["unknown_feature"]
    assert not ValidationAgent.check_features(columns)

# Test that duplicate features are rejected.
def test_duplicate_features():
    columns = FEATURES + ["age"]
    assert not ValidationAgent.check_features(columns)

# Test that missing features are rejected.
def test_missing_features():
    columns = FEATURES[:-1]
    assert not ValidationAgent.check_features(columns)

# Test that separate datasets are accepted.
def test_no_data_overlap():
    state = {
        "train_indices": [0, 1, 2, 3],
        "test_indices": [4, 5],
    }

    assert ValidationAgent.check_split_overlap(state)

# Test that overlapping datasets are rejected.
def test_data_overlap():
    state = {
        "train_indices": [0, 1, 2, 3],
        "test_indices": [3, 4, 5],
    }

    assert not ValidationAgent.check_split_overlap(state)

# Test that hold-out data is not in shared state.
def test_holdout_isolation():
    state = {
        "status": "running",
        "train_indices": [0, 1, 2],
        "test_indices": [3, 4],
    }

    assert ValidationAgent.check_holdout_isolation(state)

# Test that exposed hold-out data is rejected.
@pytest.mark.parametrize(
    "key",
    [
        "X_test",
        "y_test",
        "X_holdout",
        "y_holdout",
        "holdout_predictions",
        "evaluation_results",
    ],
)
def test_exposed_holdout_data(key):
    state = {
        key: [1, 2, 3],
    }

    assert not ValidationAgent.check_holdout_isolation(
        state
    )

# Test that all leakage probes pass.
def test_leakage_probes():
    agent = ValidationAgent()
    results = agent.run_leakage_probes()

    assert len(results) == 6
    assert all(results.values())

# Test that failed validation blocks evaluation.
def test_failed_validation_route():
    state = {
        "validation_report": {
            "verdict": "STOP",
        },
    }

    assert (
        SupervisorAgent.validation_route(state)
        == "rejected"
    )

# Test that successful validation allows evaluation.
def test_successful_validation_route():
    state = {
        "validation_report": {
            "verdict": "GO",
        },
    }

    assert (
        SupervisorAgent.validation_route(state)
        == "approved"
    )

# Test that missing approval blocks evaluation.
def test_missing_validation_route():
    state = {}
    assert (
        SupervisorAgent.validation_route(state)
        == "rejected"
    )

# Test that hold-out access requires approval.
def test_unauthorized_holdout_access():
    agent = DataLoaderAgent()
    with pytest.raises(PermissionError):
        agent.release_holdout({
            "verdict": "STOP",
        })

# Test that hold-out data can only be released once.
def test_repeated_holdout_access():
    agent = DataLoaderAgent()

    # Use fake data instead of the real dataset.
    agent._holdout = (
        ["fake_features"],
        [0],
    )

    approval = {
        "verdict": "GO",
    }

    holdout = agent.release_holdout(approval)

    assert holdout is not None
    assert agent._holdout_released is True

    with pytest.raises(RuntimeError):
        agent.release_holdout(approval)