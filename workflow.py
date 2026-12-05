# Prepare & run multi-agent workflow

import json
from langchain_ollama import ChatOllama
from agents.supervisor_agent import SupervisorAgent
from config import (
    REPORTS_DIR,
    LOGS_DIR,
    get_settings,
    validate_settings,
    create_directories,
    get_public_config,
)

from utils.skill_loader import (
    validate_required_skills,
)

# Check for a previous hold-out evaluation.
def check_previous_evaluation():
    lock_path = (
        REPORTS_DIR
        / "holdout_evaluation.lock"
    )

    # Do not overwrite a previous experiment.
    if lock_path.exists():
        raise RuntimeError(
            "A hold-out evaluation has already started. "
            "Keep the existing results and lock file. "
            "Do not repeat evaluation to improve scores."
        )

# Save information as a JSON file.
def save_json(file_path, content):
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with file_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False,
        )

# Create the local language model.
def create_llm(settings):

    # Allow deterministic development mode.
    if not settings.use_llm:return None

    # Create the local Ollama language model.
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        format="json",
    )

    return llm

# Prepare the project before execution.
def prepare_workflow(settings):

    # Protect previous evaluation results.
    check_previous_evaluation()

    # Check the project configuration.
    validate_settings(settings)

    # Check all required skill files.
    skill_hashes = validate_required_skills()

    # Create output folders.
    create_directories()

    # Save settings without private credentials.
    save_json(
        REPORTS_DIR / "project_config.json",
        get_public_config(settings),
    )

    # Record the skill fingerprints.
    save_json(
        LOGS_DIR / "skill_manifest.json",
        skill_hashes,
    )

    return skill_hashes

# Create the supervisor and its agents.
def build_workflow(settings):
    llm = create_llm(settings)

    supervisor = SupervisorAgent(
        llm=llm,
    )

    return supervisor

# Run the complete data science workflow.
def run_workflow(settings=None):
    if settings is None:settings = get_settings()

    # Validate everything before running.
    prepare_workflow(settings)

    # Create the multi-agent system.
    supervisor = build_workflow(settings)

    # Run the LangGraph workflow.
    final_state = supervisor.run()

    return final_state