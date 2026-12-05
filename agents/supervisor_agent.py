# Coordinates the multi-agent data science workflow and provides shared functionality for all agents.

import hashlib      # Create secure hashes
import json         # Work with JSON data
import logging      # Create log messages
from datetime import datetime, timezone  # Work with dates and times
from pathlib import Path                 # Work with file paths

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState
from typing import Any, TypedDict


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = PROJECT_ROOT / "skills"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Constants used throughout the project
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
SELECTION_METRIC = "f1"

# Prediction target
TARGET = "survived"

# Numerical input features
NUMERIC_FEATURES = [
    "age",
    "sibsp",
    "parch",
    "fare",
]

# Categorical input features
CATEGORICAL_FEATURES = [
    "pclass",
    "sex",
    "embarked",
]

# Combine all features
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Features not allowed for training
FORBIDDEN_FEATURES = {
    "survived",
    "alive",
    "boat",
    "body",
}

# Model evaluation metrics
METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

class WorkflowState(TypedDict, total=False):
    # Stores data shared between agents

    run_id: str
    status: str
    X_train: Any
    y_train: Any
    train_indices: list
    test_indices: list
    split_summary: dict
    eda_summary: dict
    preprocessor: Any
    pipelines: dict
    cv_results: dict
    selected_model: str
    fitted_models: dict
    validation_report: dict
    evaluation_results: dict
    execution_log: list
    agent_decisions: list
    report_path: str

class BaseAgent:
    # Base class used by all agents

    def __init__(self, name, skill_name, llm=None):
        self.name = name
        self.skill_name = skill_name
        self.llm = llm
        self.logger = logging.getLogger(name)

        # Path to the agent's skill file
        self.skill_path = (
            SKILLS_DIR / skill_name / "SKILL.md"
        )

        self.skill = self.load_skill()

    def load_skill(self):
        # Read instructions from SKILL.md

        if not self.skill_path.is_file():
            raise FileNotFoundError(
                f"Missing skill file: {self.skill_path}"
            )

        content = self.skill_path.read_text(
            encoding="utf-8"
        )

        if not content.strip():
            raise ValueError(
                f"Empty skill file: {self.skill_path}"
            )

        return content

    def log(self, state, message):
        # Save a log message

        entry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "agent": self.name,
            "message": message,
        }

        state.setdefault(
            "execution_log", []
        ).append(entry)

        self.logger.info(message)

    def consult_skill(self, state, task, context):
        # Ask the skill/LLM for approval

        if self.llm is None:
            # Run without an LLM
            decision = {
                "verdict": "GO",
                "reason": (
                    "Deterministic execution mode. "
                    "Python safety checks remain active."
                ),
                "mode": "deterministic",
            }

        else:
            # Send task details to the LLM
            messages = [
                (
                    "system",
                    f"""
You are the {self.name}.

Follow these skill instructions:

{self.skill}

Review the assigned task and supplied context.

Return only a JSON object with:
- verdict: GO, FIX-FIRST, or STOP
- reason: a concise explanation

Do not fabricate results.
Do not request hold-out data.
Do not modify the evaluation protocol.
""",
                ),
                (
                    "human",
                    json.dumps(
                        {
                            "task": task,
                            "context": context,
                        },
                        default=str,
                    ),
                ),
            ]

            response = self.llm.invoke(messages)

            try:
                # Convert LLM response to JSON
                decision = json.loads(
                    response.content
                )

                # Check valid decision value
                if decision.get("verdict") not in {
                    "GO",
                    "FIX-FIRST",
                    "STOP",
                }:
                    raise ValueError(
                        "Invalid agent verdict."
                    )

                # Check explanation exists
                if not isinstance(
                    decision.get("reason"), str
                ):
                    raise ValueError(
                        "Missing decision explanation."
                    )

                decision["mode"] = "llm"

            except (ValueError, TypeError, AttributeError):
                # Stop if response is invalid
                decision = {
                    "verdict": "STOP",
                    "reason": (
                        "Invalid LLM response. "
                        "Execution stopped safely."
                    ),
                    "mode": "llm",
                }

        # Save the agent's decision
        state.setdefault(
            "agent_decisions", []
        ).append({
            "agent": self.name,
            "skill": self.skill_name,
            "skill_sha256": hashlib.sha256(
                self.skill.encode("utf-8")
            ).hexdigest(),
            "task": task,
            **decision,
        })

        self.log(
            state,
            f"Skill decision: {decision['verdict']}"
        )

        # Stop workflow if not approved
        if decision["verdict"] != "GO":
            raise RuntimeError(
                f"{self.name}: {decision['reason']}"
            )

        return decision

    @staticmethod
    def write_json(path, content):
        # Save data as a JSON file

        path = Path(path)

        # Create folder if needed
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                content,
                file,
                indent=4,
                default=str,
                allow_nan=False,
            )

class SupervisorAgent(BaseAgent):
    # Controls the workflow process

    def __init__(self, llm=None):
        super().__init__(
            name="Supervisor Agent",
            skill_name="supervisor",
            llm=llm,
        )

        # Import agents here to avoid circular imports
        from .data_loader_agent import DataLoaderAgent
        from .eda_agent import EDAAgent
        from .preprocessing_agent import PreprocessingAgent
        from .modeling_agent import ModelingAgent
        from .validation_agent import ValidationAgent
        from .evaluation_agent import EvaluationAgent
        from .reporting_agent import ReportingAgent

        # Create all agents
        self.data_loader = DataLoaderAgent(llm)
        self.eda = EDAAgent(llm)
        self.preprocessing = PreprocessingAgent(llm)
        self.modeling = ModelingAgent(llm)
        self.validation = ValidationAgent(llm)

        self.evaluation = EvaluationAgent(
            holdout_provider=self.data_loader.release_holdout,
            llm=llm,
        )

        self.reporting = ReportingAgent(llm)

        # Build workflow graph
        self.workflow = self.build_workflow()

    def initialize(self, state):
        # Start workflow execution

        state["status"] = "running"

        # Get approval from supervisor
        self.consult_skill(
            state,
            task="Approve the data science workflow.",
            context={
                "dataset": "Titanic",
                "target": TARGET,
                "features": FEATURES,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "cv_folds": CV_FOLDS,
                "selection_metric": SELECTION_METRIC,
                "metrics": METRICS,
            },
        )

        self.log(
            state,
            "Multi-agent workflow initialized."
        )

        return state

    def build_workflow(self):
        # Create workflow steps

        graph = StateGraph(WorkflowState)

        # Add workflow nodes
        graph.add_node(
            "supervisor", self.initialize
        )
        graph.add_node(
            "data_loader", self.data_loader.run
        )
        graph.add_node(
            "eda", self.eda.run
        )
        graph.add_node(
            "preprocessing", self.preprocessing.run
        )
        graph.add_node(
            "modeling", self.modeling.run
        )
        graph.add_node(
            "validation", self.validation.run
        )
        graph.add_node(
            "evaluation", self.evaluation.run
        )
        graph.add_node(
            "reporting", self.reporting.run
        )

        # Define workflow order
        graph.add_edge(START, "supervisor")
        graph.add_edge("supervisor", "data_loader")
        graph.add_edge("data_loader", "eda")
        graph.add_edge("eda", "preprocessing")
        graph.add_edge("preprocessing", "modeling")
        graph.add_edge("modeling", "validation")

        # Choose next step based on validation result
        graph.add_conditional_edges(
            "validation",
            self.validation_route,
            {
                "approved": "evaluation",
                "rejected": "reporting",
            },
        )

        graph.add_edge("evaluation", "reporting")
        graph.add_edge("reporting", END)

        # Final workflow graph
        return graph.compile()

    @staticmethod
    def validation_route(state):
        # Decide what happens after validation

        verdict = state.get(
            "validation_report", {}
        ).get("verdict")

        if verdict == "GO":
            return "approved"

        return "rejected"

    def run(self):
        # Run the entire workflow

        ARTIFACTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Starting workflow state
        initial_state = {
            "run_id": datetime.now(
                timezone.utc
            ).strftime("%Y%m%dT%H%M%S%fZ"),
            "status": "initialized",
            "execution_log": [],
            "agent_decisions": [],
        }

        try:
            # Execute workflow
            final_state = self.workflow.invoke(
                initial_state
            )

            return final_state

        except Exception as error:
            # Log workflow failure
            self.logger.exception(
                "Workflow execution failed."
            )

            # Save error details
            self.write_json(
                ARTIFACTS_DIR / "logs" / "failure.json",
                {
                    "run_id": initial_state["run_id"],
                    "status": "failed",
                    "error": str(error),
                },
            )

            raise