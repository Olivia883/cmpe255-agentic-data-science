# Recover the final report using saved experiment results.
# This script does not train or evaluate any models.

import hashlib
import json
from pathlib import Path
from agents.reporting_agent import ReportingAgent

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
LOGS_DIR = ARTIFACTS_DIR / "logs"

def load_json(path):
    # Load an existing JSON artifact.
    if not path.is_file():
        raise FileNotFoundError(
            f"Required artifact not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

def fingerprint(path):
    # Calculate a file fingerprint.
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def require(condition, message):
    # Stop recovery if required evidence is invalid.
    if not condition:
        raise RuntimeError(message)

def main():
    # Identify protected experiment artifacts.
    protected_files = [
        REPORTS_DIR / "holdout_evaluation.lock",
        REPORTS_DIR / "holdout_evaluation.json",
        REPORTS_DIR / "holdout_metrics.csv",
        REPORTS_DIR / "validation_report.json",
        REPORTS_DIR / "model_selection.json",
        REPORTS_DIR / "cross_validation_results.json",
        REPORTS_DIR / "cross_validation_results.csv",
        REPORTS_DIR / "dataset_summary.json",
        REPORTS_DIR / "split_indices.json",
        LOGS_DIR / "failure.json",
    ]

    # Protect existing models and figures.
    protected_files.extend(
        path for path in
        (ARTIFACTS_DIR / "models").rglob("*")
        if path.is_file()
    )

    protected_files.extend(
        path for path in
        (ARTIFACTS_DIR / "figures").rglob("*")
        if path.is_file()
    )

    # Record fingerprints before recovery.
    original_hashes = {
        path: fingerprint(path)
        for path in protected_files
    }

    # Load existing experiment results.
    split = load_json(
        REPORTS_DIR / "dataset_summary.json"
    )

    eda = load_json(
        REPORTS_DIR / "eda_summary.json"
    )

    cv_results = load_json(
        REPORTS_DIR / "cross_validation_results.json"
    )

    validation = load_json(
        REPORTS_DIR / "validation_report.json"
    )

    evaluation = load_json(
        REPORTS_DIR / "holdout_evaluation.json"
    )

    selection = load_json(
        REPORTS_DIR / "model_selection.json"
    )

    failure = load_json(
        LOGS_DIR / "failure.json"
    )

    # Read the original evaluation lock.
    lock_text = (
        REPORTS_DIR / "holdout_evaluation.lock"
    ).read_text(encoding="utf-8")

    # Verify the saved evaluation evidence.
    require(
        validation["verdict"] == "GO",
        "Validation did not approve evaluation."
    )

    require(
        validation["passed_checks"] == validation["total_checks"],
        "Not all validation checks passed."
    )

    require(
        all(validation["checks"].values()),
        "A protocol check failed."
    )

    require(
        all(validation["leakage_probes"].values()),
        "A leakage probe failed."
    )

    require(
        evaluation["evaluation_scope"] == "holdout_only",
        "Unexpected evaluation scope."
    )

    require(
        evaluation["selection_changed"] is False,
        "Model selection changed during evaluation."
    )

    require(
        evaluation["models_refitted_on_holdout"] is False,
        "Models were refitted on hold-out data."
    )

    require(
        evaluation["holdout_rows"] == split["holdout_rows"],
        "Hold-out row counts do not match."
    )

    require(
        split["overlapping_indices"] == 0,
        "Training and hold-out rows overlap."
    )

    require(
        split["stratification_verified"] is True,
        "Stratification was not verified."
    )

    selected_model = evaluation["selected_model"]

    require(
        selection["selected_model"] == selected_model,
        "Saved model selections do not match."
    )

    require(
        f"Selected model: {selected_model}" in lock_text,
        "Selected model does not match the evaluation lock."
    )

    require(
        f"Run ID: {failure['run_id']}" in lock_text,
        "Failure log and evaluation lock run IDs do not match."
    )

    # Verify training-only model selection.
    candidates = {
        name: metrics["f1"]["mean"]
        for name, metrics in cv_results.items()
        if name != "dummy_baseline"
    }

    require(
        bool(candidates),
        "No candidate models were found."
    )

    expected_model = sorted(
        candidates,
        key=lambda name: (-candidates[name], name),
    )[0]

    require(
        selected_model == expected_model,
        "Selected model does not match training CV results."
    )

    # Reconstruct only the reporting state.
    state = {
        "run_id": failure["run_id"],
        "status": "reporting_recovery",
        "split_summary": split,
        "eda_summary": eda,
        "cv_results": cv_results,
        "selected_model": selected_model,
        "validation_report": validation,
        "evaluation_results": evaluation,
        "execution_log": [],
        "agent_decisions": [],
        "reporting_recovery": True,
    }

    print("Saved experiment verification: PASSED")
    print("Selected model:", selected_model)
    print("Validation verdict:", validation["verdict"])
    print("Hold-out rows:", evaluation["holdout_rows"])

    # Recover reporting only using deterministic mode.
    reporter = ReportingAgent(llm=None)

    try:
        final_state = reporter.run(state)
    finally:
        # Verify protected artifacts were not changed.
        for path, original_hash in original_hashes.items():
            require(
                fingerprint(path) == original_hash,
                f"Protected artifact changed: {path}"
            )

    print("\nReporting recovery: PASSED")
    print("Status:", final_state["status"])
    print("Final report:", final_state["report_path"])
    print("Original evaluation artifacts: UNCHANGED")
    print("Original hold-out lock: PRESERVED")
    print("Models retrained: NO")
    print("Hold-out reevaluated: NO")

if __name__ == "__main__":
    main()