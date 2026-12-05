# Shared functions for model evaluation

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# Metrics required by the project.
METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
)

# Check that classification inputs are valid.
def validate_predictions(
    y_true,
    y_pred,
    y_probability,
):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_probability = np.asarray(
        y_probability,
        dtype=float,
    )

    # Require one-dimensional inputs.
    if any(
        values.ndim != 1
        for values in (
            y_true,
            y_pred,
            y_probability,
        )
    ):

        raise ValueError(
            "Evaluation inputs must be one-dimensional."
        )

    # Check that inputs have matching lengths.
    if not (
        len(y_true)
        == len(y_pred)
        == len(y_probability)
    ):

        raise ValueError(
            "Evaluation inputs must have matching lengths."
        )

    # Reject empty inputs.
    if len(y_true) == 0:
        raise ValueError(
            "Evaluation inputs cannot be empty."
        )

    # Both classes are needed for ROC-AUC.
    if set(y_true.tolist()) != {0, 1}:
        raise ValueError(
            "True labels must contain both classes."
        )

    # Predictions must be binary.
    if not set(y_pred.tolist()).issubset({0, 1}):
        raise ValueError(
            "Predictions must contain only 0 or 1."
        )

    # Reject invalid probabilities.
    if not np.isfinite(y_probability).all():
        raise ValueError(
            "Probabilities must be finite."
        )

    if (
        np.any(y_probability < 0)
        or np.any(y_probability > 1)
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return y_true, y_pred, y_probability

# Calculate all required metrics.
def calculate_metrics(
    y_true,
    y_pred,
    y_probability,
):

    y_true, y_pred, y_probability = (
        validate_predictions(
            y_true,
            y_pred,
            y_probability,
        )
    )

    metrics = {
        # Overall correct predictions.
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        # Correct positive predictions.
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        # Correctly identified positive cases.
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        # Balance between precision and recall.
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        # Measure class ranking performance.
        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_probability,
            )
        ),
    }

    return metrics

# Create a confusion matrix.
def calculate_confusion_matrix(
    y_true,
    y_pred,
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    return matrix.tolist()

# Create a detailed classification report.
def calculate_classification_report(
    y_true,
    y_pred,
):

    return classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        output_dict=True,
        zero_division=0,
    )

# Summarize cross-validation scores.
def summarize_fold_scores(scores):
    scores = np.asarray(
        scores,
        dtype=float,
    )

    # Require a nonempty list of scores.
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError(
            "Fold scores must be a nonempty list."
        )

    # Reject invalid scores.
    if not np.isfinite(scores).all():
        raise ValueError(
            "Fold scores must be finite."
        )

    if (
        np.any(scores < 0)
        or np.any(scores > 1)
    ):

        raise ValueError(
            "Fold scores must be between 0 and 1."
        )

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "fold_scores": scores.tolist(),
    }