# Load and validate agent skill files.

import hashlib
from pathlib import Path

# Locate the project and skills folders.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

SKILLS_DIR = PROJECT_ROOT / "skills"

# Skills required by the workflow.
REQUIRED_SKILLS = (
    "supervisor",
    "data-loading",
    "exploratory-data-analysis",
    "preprocessing",
    "model-training",
    "leakage-detection",
    "model-evaluation",
    "reporting",
)

# Find the location of a skill file.
def get_skill_path(skill_name):

    # Reject unknown skill names.
    if skill_name not in REQUIRED_SKILLS:

        raise ValueError(
            f"Unknown skill: {skill_name}"
        )

    return SKILLS_DIR / skill_name / "SKILL.md"

# Read instructions from a skill file.
def load_skill(skill_name):
    skill_path = get_skill_path(skill_name)

    # Check that the file exists.
    if not skill_path.is_file():
        raise FileNotFoundError(
            f"Skill file not found: {skill_path}"
        )

    # Read the Markdown instructions.
    content = skill_path.read_text(
        encoding="utf-8"
    )

    # Reject empty skill files.
    if not content.strip():

        raise ValueError(
            f"Skill file is empty: {skill_path}"
        )

    return content

# Create a fingerprint for a skill.
def get_skill_hash(skill_name):
    content = load_skill(skill_name)
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

# Find available skill files.
def list_available_skills():
    available_skills = []

    for skill_name in REQUIRED_SKILLS:
        skill_path = get_skill_path(skill_name)

        if skill_path.is_file():
            available_skills.append(skill_name)

    return sorted(available_skills)

# Check that all required skills are ready.
def validate_required_skills():
    skill_hashes = {}

    for skill_name in REQUIRED_SKILLS:

        # Loading also checks for empty files.
        skill_hashes[skill_name] = get_skill_hash(
            skill_name
        )

    return skill_hashes