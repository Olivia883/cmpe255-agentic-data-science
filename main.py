import sys
import logging
import argparse
from dataclasses import replace
from config import (
    PROJECT_NAME,
    COURSE_NAME,
    DATASET_NAME,
    ARTIFACTS_DIR,
    get_settings,
)

from workflow import run_workflow

# Configure terminal logging.
def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        ),
        datefmt="%H:%M:%S",
    )

# Read terminal arguments
def parse_arguments():
    parser = argparse.ArgumentParser(
        description=PROJECT_NAME,
    )

    parser.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Run without an LLM. "
            "For development only."
        ),
    )

    return parser.parse_args()

# Display project information
def print_header(settings):
    print("\n" + "=" * 65)
    print(PROJECT_NAME)
    print("=" * 65)
    print(f"Course: {COURSE_NAME}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Random Seed: {settings.random_state}")
    print(
        f"Training Size: "
        f"{1 - settings.test_size:.0%}"
    )

    print(
        f"Hold-out Size: "
        f"{settings.test_size:.0%}"
    )

    print(
        f"CV Folds: {settings.cv_folds}"
    )

    print(
        f"Selection Metric: "
        f"{settings.selection_metric.upper()}"
    )

    if settings.use_llm:
        print("Mode: LLM-Assisted")
        print("LLM Provider: Ollama")
        print(f"LLM Model: {settings.ollama_model}")
        print(f"LLM Server: {settings.ollama_base_url}")
        print("Inference: Local")

    else:
        print("Mode: Deterministic")

    print("=" * 65)

# Display cross-validation results.
def print_cv_results(state):
    results = state.get(
        "cv_results",
        {},
    )

    if not results:
        print(
            "\nCross-validation results are unavailable."
        )

        return

    print("\nCROSS-VALIDATION RESULTS")
    print("-" * 65)

    for model_name, metrics in results.items():
        print(f"\nModel: {model_name}")
        for metric_name, values in metrics.items():
            mean = values["mean"]
            std = values["std"]
            print(
                f"{metric_name.upper():12}"
                f"{mean:.4f} +/- {std:.4f}"
            )

# Display validation results
def print_validation_results(state):
    report = state.get(
        "validation_report",
        {},
    )

    if not report:
        print(
            "\nValidation results are unavailable."
        )

        return

    print("\nVALIDATION RESULTS")
    print("-" * 65)
    print(
        f"Verdict: "
        f"{report.get('verdict', 'UNKNOWN')}"
    )

    print(
        f"Passed Checks: "
        f"{report.get('passed_checks', 0)}"
        f"/{report.get('total_checks', 0)}"
    )

    # Display each validation check.
    for name, passed in report.get(
        "checks",
        {},
    ).items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")

    # Display intentional leakage tests.
    print("\nLeakage Probes:")

    for name, passed in report.get(
        "leakage_probes",
        {},
    ).items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")

    # Display failed checks.
    for name in report.get(
        "failed_checks",
        [],
    ):

        print(f"Failed Check: {name}")

    for name in report.get(
        "failed_probes",
        [],
    ):

        print(f"Failed Probe: {name}")

# Display final hold-out results
def print_holdout_results(state):
    evaluation = state.get(
        "evaluation_results",
        {},
    )

    if not evaluation:
        print(
            "\nHold-out evaluation was not completed."
        )

        return

    results = evaluation.get(
        "results",
        {},
    )

    if not results:
        print(
            "\nHold-out metrics are unavailable."
        )

        return

    print("\nFINAL HOLD-OUT RESULTS")
    print("-" * 65)

    for model_name, result in results.items():
        print(f"\nModel: {model_name}")
        metrics = result.get(
            "metrics",
            {},
        )

        for metric_name, score in metrics.items():
            print(
                f"  {metric_name.upper():12} "
                f"{score:.4f}"
            )

        # Display the confusion matrix.
        matrix = result.get(
            "confusion_matrix",
            [],
        )

        if matrix:
            print("\n  Confusion Matrix:")
            for row in matrix:
                print(f"  {row}")

# Display the final workflow summary
def print_summary(state):
    print("\n" + "=" * 65)
    print("WORKFLOW SUMMARY")
    print("=" * 65)
    print(
        f"Run ID: "
        f"{state.get('run_id', 'Unavailable')}"
    )

    print(
        f"Status: "
        f"{state.get('status', 'Unknown')}"
    )

    print(
        f"Selected Model: "
        f"{state.get('selected_model', 'Unavailable')}"
    )

    print(
        f"Agent Decisions: "
        f"{len(state.get('agent_decisions', []))}"
    )

    print_cv_results(state)
    print_validation_results(state)
    print_holdout_results(state)
    print("\nGENERATED ARTIFACTS")
    print("-" * 65)

    print(f"Artifacts Folder: {ARTIFACTS_DIR}")
    report_path = state.get("report_path")

    if report_path:
        print(f"Final Report: {report_path}")

    print("=" * 65)

# Start the project
def main():
    configure_logging()
    try:
        args = parse_arguments()
        settings = get_settings()

        # Allow development without a language model.
        if args.deterministic:
            settings = replace(
                settings,
                use_llm=False,
            )

        print_header(settings)

        # Do not consume the real hold-out in development.
        if not settings.use_llm:
            print(
                "\nDeterministic development mode "
                "does not run the official experiment."
            )

            print(
                "Run the synthetic-data tests instead:"
            )

            print("python -m pytest tests/ -v")
            return 0

        print("\nStarting multi-agent workflow...")

        # Run all agents
        final_state = run_workflow(settings)

        # Display the actual results
        print_summary(final_state)

        # Check whether the workflow succeeded
        if final_state.get("status") == "completed":
            print(
                "\nWorkflow completed successfully."
            )

            return 0

        print(
            "\nWorkflow ended without "
            "successful completion."
        )

        return 1

    except KeyboardInterrupt:
        print("\nWorkflow stopped by the user.")
        return 130

    except Exception as error:
        # Display the error type without exposing private information.
        print(
            f"\nWorkflow failed: "
            f"{type(error).__name__}"
        )

        if isinstance(
            error,
            (
                ValueError,
                FileNotFoundError,
                RuntimeError,
            ),
        ):

            # Show recognized configuration and workflow errors.
            message = str(error)
            safe_prefixes = (
                "An Ollama model must be specified",
                "An Ollama base URL must be specified",
                "Ollama must use the local server",
                "Skill file not found",
                "Skill file is empty",
                "A hold-out evaluation has already started",
                "Random seed must remain",
                "Hold-out size must remain",
                "Five CV folds are required",
                "Model selection must use F1-score",
                "Forbidden features were detected",
                "Feature configuration is incorrect",
            )

            if message.startswith(safe_prefixes):
                print(message)

        print(
            "Check the configuration, Ollama server, "
            "and available workflow logs."
        )

        return 1

# Run only when this file is executed.
if __name__ == "__main__":
    sys.exit(main())