from typing import Literal

from pydantic import BaseModel, Field


class ObjectiveAnalysis(BaseModel):

    #Goal
    goal: str = Field(description="The primary outcome the human wants to achieve")
    context: str = Field(description="Relevant business, technical, or situational context")
    success_metric: str | None = Field(default=None, description="How success should be measured")
    target: str | None = Field(default=None,description="Specific target the organization should achieve")
    time_horizon: str | None = Field(default=None,description="When the goal should be achieved")
    constraints: list[str] = Field(default_factory=list,description="Known limitations or restrictions")
    ambiguities: list[str] = Field(default_factory=list,description="Things that are unclear or require clarification")

class AmbiguityCheck(BaseModel):
    is_sufficiently_defined: bool = Field(
        description="Whether the objective contains enough information to proceed"
    )
    reasons: list[str] = Field(
        default_factory=list,
        description="Why the objective is or is not sufficiently defined"
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Information that must be clarified before planning"
    )

class PlanStep(BaseModel):
    step_id: int = Field(
        description="Unique sequential identifier for the step"
    )

    name: str = Field(
        description="Short name for the task"
    )

    objective: str = Field(
        description="What this task is trying to accomplish"
    )

    dependencies: list[int] = Field(
        default_factory=list,
        description="IDs of steps that must be completed first"
    )

    required_capabilities: list[str] = Field(
        default_factory=list,
        description="Capabilities or tools required to complete this task"
    )


class Plan(BaseModel):
    strategy: str = Field(
        description="The overall approach for achieving the objective"
    )

    steps: list[PlanStep] = Field(
        default_factory=list,
        description="The ordered high-level steps that make up the plan"
    )

    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made where information was missing"
    )

    risks: list[str] = Field(
        default_factory=list,
        description="Important risks that could prevent the plan from succeeding"
    )


class Task(BaseModel):
    task_id: int = Field(
        description="Unique sequential identifier for the task"
    )

    plan_step_id: int = Field(
        description="The id of the plan step this task was derived from"
    )

    name: str = Field(
        description="Short name for the task"
    )

    description: str = Field(
        description="Concrete description of the work to be performed"
    )

    required_capability: str = Field(
        description="The single capability or tool needed to execute this task"
    )

    dependencies: list[int] = Field(
        default_factory=list,
        description="task_ids of tasks that must be completed before this one"
    )

    acceptance_criteria: str = Field(
        description="How to tell whether this task has been completed successfully"
    )


class TaskDecomposition(BaseModel):
    tasks: list[Task] = Field(
        default_factory=list,
        description="The concrete executable tasks derived from the plan"
    )


# The registry of agent types the organization can call on. Declaring it as a
# Literal means Groq's constrained decoding can only emit one of these, so the
# matcher cannot invent an agent type that has no implementation behind it.
AgentType = Literal[
    "research_agent",
    "data_analysis_agent",
    "coding_agent",
    "marketing_agent",
    "writing_agent",
    "reasoning_agent",
    "web_research_agent",
]


class AgentAssignment(BaseModel):
    task_id: int = Field(
        description="The id of the task this assignment is for"
    )

    agent_type: AgentType = Field(
        description="The type of agent best suited to execute the task"
    )

    reasoning: str = Field(
        description="Why this agent type is the right fit for the task"
    )


class AgentAssignmentPlan(BaseModel):
    assignments: list[AgentAssignment] = Field(
        default_factory=list,
        description="One assignment for every task, in task_id order"
    )


# The tool registry, mirroring AgentType above. Constrained decoding means the
# factory cannot assign a tool that has no implementation behind it.
ToolName = Literal[
    "web_search",
    "scrape_url",
    "calculator",
]


class AgentConfig(BaseModel):
    task_id: int = Field(
        description="The id of the task this agent will execute"
    )

    agent_type: AgentType = Field(
        description="The agent type assigned to this task"
    )

    system_prompt: str = Field(
        description=(
            "The system prompt for this agent, specialised for this specific "
            "task. Should state what the agent is doing and what a good result "
            "looks like."
        )
    )

    allowed_tools: list[ToolName] = Field(
        default_factory=list,
        description="The tools this agent may call while executing the task"
    )

    max_iterations: int = Field(
        default=5,
        description="Maximum reasoning/tool-call iterations before stopping"
    )


class AgentConfigPlan(BaseModel):
    configs: list[AgentConfig] = Field(
        default_factory=list,
        description="One agent configuration for every task, in task_id order"
    )

    unmet_capabilities: list[str] = Field(
        default_factory=list,
        description=(
            "Capabilities required by tasks that no available tool can provide"
        )
    )


class TaskResult(BaseModel):
    task_id: int
    status: Literal["success", "failed", "skipped"]
    output: str
    tools_used: list[str] = Field(default_factory=list)
    error: str | None = None


class TaskEvaluation(BaseModel):
    task_id: int = Field(description="The task being evaluated")

    passed: bool = Field(
        description="Whether the result meets the task's acceptance criteria"
    )

    reasoning: str = Field(
        description="Why the result does or does not meet the criteria"
    )


class Evaluation(BaseModel):
    task_evaluations: list[TaskEvaluation] = Field(
        default_factory=list,
        description="One evaluation per executed task"
    )

    overall_success: bool = Field(
        description="Whether the objective's success metric has been met"
    )

    failure_summary: str = Field(
        default="",
        description="What is missing or wrong, if the objective was not met"
    )

    recommended_action: Literal[
        "accept",
        "retry_tasks",
        "replan_tasks",
        "replan_strategy",
    ] = Field(
        description=(
            "accept: the objective is met. "
            "retry_tasks: results were poor but the tasks were right. "
            "replan_tasks: the strategy is right but the tasks were wrong. "
            "replan_strategy: the whole approach was wrong."
        )
    )
