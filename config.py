# Configuration settings

import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv

# Reuse the existing agent settings.
from agents.supervisor_agent import (
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
    TARGET,
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_FEATURES,
    METRICS,
    SELECTION_METRIC,
)

# Locate the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent

# Define project folders.
DATA_DIR = PROJECT_ROOT / "data"
SKILLS_DIR = PROJECT_ROOT / "skills"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
LOGS_DIR = ARTIFACTS_DIR / "logs"
TESTS_DIR = PROJECT_ROOT / "tests"

# Load environment variables.
load_dotenv(PROJECT_ROOT / ".env")

# General project information.
PROJECT_NAME = "Agentic Data Science System"
COURSE_NAME = "CMPE 255 - Data Mining"
DATASET_NAME = "Titanic"
DATASET_SOURCE = (
    "https://github.com/mwaskom/"
    "seaborn-data/blob/master/titanic.csv"
)

# Store project settings.
@dataclass(frozen=True)
class Settings:
    project_name: str = PROJECT_NAME
    course_name: str = COURSE_NAME
    dataset_name: str = DATASET_NAME
    random_state: int = RANDOM_STATE
    test_size: float = TEST_SIZE
    cv_folds: int = CV_FOLDS
    target: str = TARGET
    selection_metric: str = SELECTION_METRIC
    use_llm: bool = True

    # Local language model settings.
    ollama_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"

# Read a true or false environment variable.
def read_boolean(name, default=True):
    value = os.getenv(name)

    if value is None:
        return default

    value = value.strip().lower()

    if value in {"true", "1", "yes"}:
        return True

    if value in {"false", "0", "no"}:
        return False

    raise ValueError(
        f"{name} must be true or false."
    )

# Load the current project settings.
def get_settings():
    return Settings(
        use_llm=read_boolean(
            "USE_LLM",
            default=True,
        ),

        ollama_model=os.getenv(
            "OLLAMA_MODEL",
            "qwen2.5:7b",
        ).strip(),

        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ).strip(),
    )

# Create folders needed by the project.
def create_directories():
    directories = [
        DATA_DIR,
        ARTIFACTS_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

# Check that the settings are valid.
def validate_settings(settings):
    if not 0 < settings.test_size < 1:
        raise ValueError(
            "Test size must be between 0 and 1."
        )

    if settings.cv_folds < 2:
        raise ValueError(
            "At least two CV folds are required."
        )

    # Check the approved evaluation protocol.
    if settings.random_state != 42:
        raise ValueError(
            "Random seed must remain 42."
        )

    if settings.test_size != 0.20:
        raise ValueError(
            "Hold-out size must remain 20%."
        )

    if settings.cv_folds != 5:
        raise ValueError(
            "Five CV folds are required."
        )

    if settings.selection_metric != "f1":
        raise ValueError(
            "Model selection must use F1-score."
        )

    # Prevent forbidden input features.
    if set(FEATURES) & FORBIDDEN_FEATURES:
        raise ValueError(
            "Forbidden features were detected."
        )

    # Check the feature groups.
    expected_features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    if set(FEATURES) != set(expected_features):
        raise ValueError(
            "Feature configuration is incorrect."
        )

    # Check the local LLM configuration.
    if settings.use_llm:
        if not settings.ollama_model:
            raise ValueError(
                "An Ollama model must be specified."
            )

        if not settings.ollama_base_url:
            raise ValueError(
                "An Ollama base URL must be specified."
            )

        # Keep the language model on the local computer.
        if settings.ollama_base_url.rstrip("/") not in {
            "http://localhost:11434",
            "http://127.0.0.1:11434",
        }:
            raise ValueError(
                "Ollama must use the local server."
            )

# Return settings that are safe to publish.
def get_public_config(settings):
    return {
        "project_name": settings.project_name,
        "course_name": settings.course_name,
        "dataset": settings.dataset_name,
        "dataset_source": DATASET_SOURCE,
        "target": settings.target,
        "features": list(FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(
            CATEGORICAL_FEATURES
        ),
        "forbidden_features": sorted(
            FORBIDDEN_FEATURES
        ),
        "random_state": settings.random_state,
        "test_size": settings.test_size,
        "cv_folds": settings.cv_folds,
        "selection_metric": settings.selection_metric,
        "metrics": list(METRICS),
        "use_llm": settings.use_llm,
        "llm_provider": (
            "ollama"
            if settings.use_llm
            else None
        ),
        "ollama_model": (
            settings.ollama_model
            if settings.use_llm
            else None
        ),
        "ollama_base_url": (
            settings.ollama_base_url
            if settings.use_llm
            else None
        ),
    }