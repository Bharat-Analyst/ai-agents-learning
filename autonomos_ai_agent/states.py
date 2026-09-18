from typing import TypedDict

from structured_llm_output import (
    Plan,
    Task,
    AgentAssignment,
    AgentConfig,
    TaskResult,
    Evaluation,
)


class ObjectiveState(TypedDict, total=False):
    # Original human request
    message: str

    # Objective analysis
    goal: str
    context: str
    success_metric: str | None
    target: str | None
    time_horizon: str | None
    constraints: list[str]
    ambiguities: list[str]

    # Ambiguity check
    is_sufficiently_defined: bool
    ambiguity_reasons: list[str]
    missing_information: list[str]

    # Human clarification
    clarification_question: str
    human_answer: str
    clarification_rounds: int

    # Planner
    plan: Plan

    # Task decomposition
    tasks: list[Task]
    task_graph_warnings: list[str]

    # Capability matching
    agent_assignments: list[AgentAssignment]
    assignment_warnings: list[str]

    # Agent factory / tool assignment
    agent_configs: list[AgentConfig]
    unmet_capabilities: list[str]
    config_warnings: list[str]

    # Execution
    task_results: list[TaskResult]
    execution_warnings: list[str]

    # Evaluation / replanning
    evaluation: Evaluation
    replan_attempts: int

    # Synthesis -- the deliverable the human actually reads
    final_output: str
    delivery_caveats: list[str]
