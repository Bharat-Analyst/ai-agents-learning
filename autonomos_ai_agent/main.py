import os
import time

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from structured_llm_output import (
    ObjectiveAnalysis,
    AmbiguityCheck,
    Plan,
    Task,
    TaskDecomposition,
    AgentAssignment,
    AgentAssignmentPlan,
    AgentConfig,
    AgentConfigPlan,
    TaskResult,
    Evaluation,
)
from agent_templates import AGENT_TEMPLATES
from states import ObjectiveState
from langgraph.types import interrupt
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from tools import TOOL_REGISTRY

load_dotenv()

GROQ_API_KEY = os.environ.get("CHAT_GROQ_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "CHAT_GROQ_KEY is not set. Add it to the .env file at the repo root."
    )

# Model notes (why this is not qwen/qwen3.6-27b any more):
#   - qwen3.6 is a reasoning model: it burns tokens on a <think> block before
#     emitting anything else, so a small max_tokens cuts it off mid-thought and
#     it never produces the structured output -> Groq `tool_use_failed`.
#   - This account's OTPM limit for qwen3.6 is 1000 output tokens/min, which is
#     not enough headroom to think *and* answer, so raising max_tokens instead
#     trips a 429.
# gpt-oss keeps its reasoning out of the token budget and has the headroom.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    max_tokens=4000
)

#structured _llm_Outputs

# method="json_schema" uses Groq's constrained decoding, so the response is
# guaranteed to match the schema. The default ("function_calling") lets the
# model hand back e.g. the string "False" for a bool field, which Groq rejects.
structred_llm = llm.with_structured_output(ObjectiveAnalysis, method="json_schema")
ambiguity_structured_llm = llm.with_structured_output(AmbiguityCheck, method="json_schema")

# How many times we're willing to go back to the human before planning anyway.
MAX_CLARIFICATION_ROUNDS = 2

# Every task costs at least one agent run at execution time, and this
# account is limited to 8000 Groq tokens/minute. Capping the decomposition
# keeps a full run inside that budget.
MAX_TASKS = 10


def objective_analysis(state : ObjectiveState) -> ObjectiveState:

    messages = [
SystemMessage(content="""
You are the objective analysis component of an autonomous AI organization.

Analyze the human's objective and extract:

- goal
- context
- success_metric
- target
- time_horizon
- constraints
- ambiguities

Do NOT create a plan.
Do NOT delegate tasks.
Do NOT execute tools.

Return only the structured ObjectiveAnalysis result.
"""),
        HumanMessage(
            content=state["message"]
        )
    ]
    results = invoke_with_retry(structred_llm, messages)

    return {
        "message": state["message"],
        "goal": results.goal,
        "context": results.context,
        "success_metric": results.success_metric,
        "target": results.target,
        "time_horizon": results.time_horizon,
        "constraints": results.constraints,
        "ambiguities": results.ambiguities,
    }

def ambiguity_check(state: ObjectiveState) -> ObjectiveState:

    messages = [
SystemMessage(content="""
You are the ambiguity-checking component of an autonomous AI organization.

Decide whether the objective contains enough information to produce a useful
HIGH-LEVEL plan. You are NOT deciding whether it is perfectly specified.

The planner that runs after you is allowed to make reasonable assumptions and
record them. So anything a competent professional could proceed on counts as
sufficient.

Set is_sufficiently_defined to FALSE only if at least one of these holds:
- The desired outcome is unclear enough that two competent planners would
  produce fundamentally different plans.
- A hard constraint is missing without which any plan would likely be invalid
  (for example: no idea of the domain, the scope, or the deliverable).

Otherwise set is_sufficiently_defined to TRUE.

Do NOT block on:
- Format, style, length, or presentation details.
- Preferences the planner can assume and write down as an assumption.
- Nice-to-have context that would only refine an already-workable plan.
- Anything the human has already answered in a clarification.

Consistency rules you MUST follow:
- If is_sufficiently_defined is false, missing_information MUST contain at
  least one specific, answerable question. Never return false with an empty
  missing_information list.
- If is_sufficiently_defined is true, leave reasons and missing_information
  empty.
- Put at most 3 items in missing_information, and only genuine blockers.

Return only the structured AmbiguityCheck result.
"""),

        HumanMessage(content=f"""
Original request:
{state["message"]}

Objective analysis:

Goal:
{state.get("goal")}

Context:
{state.get("context")}

Success metric:
{state.get("success_metric")}

Target:
{state.get("target")}

Time horizon:
{state.get("time_horizon")}

Constraints:
{state.get("constraints")}

Identified ambiguities:
{state.get("ambiguities")}

Clarification the human has ALREADY provided (do not ask for any of this again):
{state.get("human_answer") or "(none yet)"}
""")
    ]

    result = invoke_with_retry(ambiguity_structured_llm, messages)

    is_defined = result.is_sufficiently_defined
    missing = result.missing_information

    # The model occasionally reports "not sufficiently defined" while listing
    # nothing to ask about. There is no question to put to the human in that
    # case, so treat it as defined rather than burning a clarification round.
    if not is_defined and not missing:
        is_defined = True

    return {
        "is_sufficiently_defined": is_defined,
        "ambiguity_reasons": result.reasons,
        "missing_information": missing,
    }



def ask_human(state: ObjectiveState) -> ObjectiveState:

    missing = state.get("missing_information") or [
        "Please add more detail about your objective."
    ]
    question = "\n".join(f"- {item}" for item in missing)

    answer = interrupt({"question": question, "missing_information": missing})

    # `answer` is whatever the caller passed to Command(resume=...), so it is
    # not guaranteed to be a string.
    if not isinstance(answer, str):
        answer = str(answer)
    answer = answer.strip()

    return {
        "human_answer": answer,
        "clarification_question": question,
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
        "message": state["message"] + "\n\nHuman clarification:\n" + answer,
    }

def route_after_ambiguity(state: ObjectiveState) -> str:

    if state.get("is_sufficiently_defined"):
        return "planner"

    if state.get("clarification_rounds", 0) >= MAX_CLARIFICATION_ROUNDS:
        print(
            f"\nStill ambiguous after {MAX_CLARIFICATION_ROUNDS} rounds "
            "- moving to planner anyway."
        )
        return "planner"

    return "ask_human"

# Bound to Plan, not PlanStep: the prompt below asks for a strategy, a list of
# steps, assumptions and risks, which is a whole plan rather than one step.
planner_llm = llm.with_structured_output(
    Plan,
    method="json_schema"
)

def planner(state: ObjectiveState) -> ObjectiveState:

    messages = [
        SystemMessage(content="""
You are the planning component of an autonomous AI organization.

Your job is to transform the analyzed human objective into an
actionable high-level plan.

Use the information provided by:
- the original objective
- objective analysis
- ambiguity analysis
- human clarification

Your responsibilities:

1. Define the overall strategy.
2. Break the objective into logical steps.
3. Define dependencies between steps.
4. Identify the capabilities required for each step.
5. Record assumptions where information is missing.
6. Identify important risks.

IMPORTANT:
- Do NOT execute any task.
- Do NOT perform research.
- Do NOT call tools.
- Do NOT delegate tasks.
- Do NOT invent facts.
- Create the plan only.

The plan will later be given to an executor/agent-selection system.
"""),

        HumanMessage(content=f"""
ORIGINAL OBJECTIVE:
{state["message"]}

OBJECTIVE ANALYSIS:

Goal:
{state.get("goal")}

Context:
{state.get("context")}

Success Metric:
{state.get("success_metric")}

Target:
{state.get("target")}

Time Horizon:
{state.get("time_horizon")}

Constraints:
{state.get("constraints")}

Known Ambiguities:
{state.get("ambiguities")}

AMBIGUITY CHECK:

Reasons:
{state.get("ambiguity_reasons")}

Missing Information:
{state.get("missing_information")}

HUMAN CLARIFICATION:
{state.get("human_answer")}
""")
    ]

    result = invoke_with_retry(planner_llm, messages)

    print("\nPLAN CREATED.")
    print(f"Strategy: {result.strategy}")
    print(f"Steps: {len(result.steps)}")

    return {
        "plan": result,
    }

task_decomposer_llm = llm.with_structured_output(
    TaskDecomposition,
    method="json_schema"
)


def format_plan(plan: Plan | None) -> str:
    """Render a Plan as readable text.

    Interpolating the Plan object directly gives the model a Python repr
    (`Plan(strategy=..., steps=[PlanStep(...)])`), which wastes tokens and is
    harder for it to read than plain text.
    """

    if plan is None:
        return "(no plan available)"

    lines = [f"Strategy: {plan.strategy}", "", "Steps:"]

    for step in plan.steps:
        deps = ", ".join(str(d) for d in step.dependencies) or "none"
        lines.append(f"  [{step.step_id}] {step.name}")
        lines.append(f"      objective: {step.objective}")
        lines.append(f"      depends on: {deps}")
        lines.append(f"      capabilities: {', '.join(step.required_capabilities) or 'none'}")

    if plan.assumptions:
        lines += ["", "Assumptions:"] + [f"  - {a}" for a in plan.assumptions]

    if plan.risks:
        lines += ["", "Risks:"] + [f"  - {r}" for r in plan.risks]

    return "\n".join(lines)


def topological_order(tasks: list[Task]) -> tuple[list[int], list[int]]:
    """Order tasks so every task follows its dependencies.

    Kahn's algorithm. Returns (ordered task_ids, task_ids that could not be
    ordered). The second list is exactly the tasks caught in a dependency
    cycle, which is how validate_task_graph detects one and how the executor
    knows what it must not run.
    """

    known = {t.task_id for t in tasks}
    remaining = {t.task_id: {d for d in t.dependencies if d in known} for t in tasks}
    ordered: list[int] = []

    while True:
        # Sorted so a given task graph always executes in the same order.
        ready = sorted(tid for tid, deps in remaining.items() if not deps)
        if not ready:
            break
        for tid in ready:
            remaining.pop(tid)
            ordered.append(tid)
        for deps in remaining.values():
            deps.difference_update(ready)

    return ordered, sorted(remaining)


def validate_task_graph(tasks: list[Task]) -> list[str]:
    """Check the task DAG the executor will consume.

    The model can emit dependencies on task_ids that don't exist, or a cycle,
    either of which would deadlock or crash an executor later. Surfacing them
    here keeps the failure next to the node that caused it.
    """

    warnings: list[str] = []
    ids = [t.task_id for t in tasks]
    known = set(ids)

    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        warnings.append(f"duplicate task_id(s): {sorted(duplicates)}")

    for task in tasks:
        dangling = [d for d in task.dependencies if d not in known]
        if dangling:
            warnings.append(f"task {task.task_id} depends on unknown task(s) {dangling}")
        if task.task_id in task.dependencies:
            warnings.append(f"task {task.task_id} depends on itself")

    _, cyclic = topological_order(tasks)
    if cyclic:
        warnings.append(f"dependency cycle among task(s): {cyclic}")

    return warnings


def task_decomposer(state: ObjectiveState) -> ObjectiveState:

    messages = [
        SystemMessage(content=f"""
You are the task decomposition component of an autonomous AI organization.

Take the approved plan and break it into concrete, executable tasks.

Each task must:
- have a unique task_id, numbered sequentially from 1
- reference the plan step it came from via plan_step_id
- describe one concrete piece of work
- identify the single capability required to execute it
- identify dependencies on other tasks, by task_id
- state acceptance criteria that can be checked objectively

A plan step may produce more than one task, but every task must trace back to
exactly one plan step.

Produce AT MOST {MAX_TASKS} tasks in total. If the plan is larger than that,
merge related work into single tasks rather than dropping any of it.

Dependencies must form a directed acyclic graph:
- only depend on task_ids that exist
- never depend on the task itself
- never create a cycle

Do not execute the tasks.
Do not create agents.
Only decompose the plan into tasks.

Return only the structured TaskDecomposition result.
"""),

        HumanMessage(content=f"""
Objective:
{state["message"]}

Goal:
{state.get("goal")}

Success metric:
{state.get("success_metric")}

Constraints:
{state.get("constraints")}

Plan:
{format_plan(state.get("plan"))}
""")
    ]

    result = invoke_with_retry(task_decomposer_llm, messages)
    warnings = validate_task_graph(result.tasks)

    print(f"\nTASKS CREATED: {len(result.tasks)}")
    for warning in warnings:
        print(f"  WARNING: {warning}")

    return {
        "tasks": result.tasks,
        "task_graph_warnings": warnings,
    }


agent_assignment_llm = llm.with_structured_output(
    AgentAssignmentPlan,
    method="json_schema"
)


def format_tasks(tasks: list[Task] | None) -> str:
    """Render the task list as readable text rather than a Python repr."""

    if not tasks:
        return "(no tasks available)"

    lines = []
    for task in tasks:
        deps = ", ".join(str(d) for d in task.dependencies) or "none"
        lines.append(f"  [{task.task_id}] {task.name}")
        lines.append(f"      description: {task.description}")
        lines.append(f"      capability needed: {task.required_capability}")
        lines.append(f"      depends on: {deps}")

    return "\n".join(lines)


def validate_assignments(
    tasks: list[Task],
    assignments: list[AgentAssignment],
) -> list[str]:
    """Check that every task got exactly one agent, and no more.

    agent_type itself is constrained by the schema, so it cannot be invalid.
    What the schema cannot enforce is coverage: the model can silently skip a
    task or assign one twice, which would leave work with no owner.
    """

    warnings: list[str] = []
    task_ids = {t.task_id for t in tasks}
    assigned = [a.task_id for a in assignments]

    unassigned = sorted(task_ids - set(assigned))
    if unassigned:
        warnings.append(f"no agent assigned for task(s): {unassigned}")

    unknown = sorted(set(assigned) - task_ids)
    if unknown:
        warnings.append(f"assignment for unknown task(s): {unknown}")

    duplicates = sorted({i for i in assigned if assigned.count(i) > 1})
    if duplicates:
        warnings.append(f"more than one agent assigned to task(s): {duplicates}")

    return warnings


def capability_matcher(state: ObjectiveState) -> ObjectiveState:

    messages = [
        SystemMessage(content="""
You are the capability-matching component of an autonomous AI organization.

For every task, determine which type of agent is best suited to execute it.

Possible agent types include:

- research_agent
- data_analysis_agent
- coding_agent
- marketing_agent
- writing_agent
- reasoning_agent
- web_research_agent

Match on the capability the task actually requires, not on the subject matter
of the objective. A writing task inside a data project is still a writing task.

Produce exactly one assignment for every task, in task_id order. Do not skip a
task, and do not assign the same task twice.

Do not execute tasks.
Do not create agents.

Only determine which agent type should handle each task.
"""),

        HumanMessage(content=f"""
Objective:
{state["message"]}

Tasks:
{format_tasks(state.get("tasks"))}
""")
    ]

    result = invoke_with_retry(agent_assignment_llm, messages)
    warnings = validate_assignments(state.get("tasks") or [], result.assignments)

    counts: dict[str, int] = {}
    for assignment in result.assignments:
        counts[assignment.agent_type] = counts.get(assignment.agent_type, 0) + 1

    print(f"\nAGENTS ASSIGNED: {len(result.assignments)}")
    for agent_type, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {agent_type}: {count}")
    for warning in warnings:
        print(f"  WARNING: {warning}")

    return {
        "agent_assignments": result.assignments,
        "assignment_warnings": warnings,
    }


agent_factory_llm = llm.with_structured_output(
    AgentConfigPlan,
    method="json_schema"
)

MAX_AGENT_ITERATIONS = 8


def format_assignments(
    tasks: list[Task],
    assignments: list[AgentAssignment],
) -> str:
    """Render each task alongside its assigned agent type and legal tools."""

    by_id = {t.task_id: t for t in tasks}
    lines = []

    for assignment in assignments:
        task = by_id.get(assignment.task_id)
        if task is None:
            continue

        template = AGENT_TEMPLATES[assignment.agent_type]
        lines.append(f"  Task {task.task_id}: {task.name}")
        lines.append(f"      description: {task.description}")
        lines.append(f"      capability needed: {task.required_capability}")
        lines.append(f"      acceptance criteria: {task.acceptance_criteria}")
        lines.append(f"      assigned agent: {assignment.agent_type}")
        lines.append(f"      tools this agent may use: {', '.join(template.permitted_tools)}")

    return "\n".join(lines)


def enforce_templates(
    configs: list[AgentConfig],
    assignments: list[AgentAssignment],
) -> tuple[list[AgentConfig], list[str]]:
    """Clamp each config to what its agent template actually permits.

    The ToolName Literal guarantees a tool exists; it does not guarantee this
    agent type is allowed to hold it. Rather than only warning, strip the
    offending tools, so an over-permissive config cannot reach the executor.
    """

    warnings: list[str] = []
    assigned_type = {a.task_id: a.agent_type for a in assignments}
    checked: list[AgentConfig] = []

    for config in configs:
        expected = assigned_type.get(config.task_id)

        if expected is not None and config.agent_type != expected:
            warnings.append(
                f"task {config.task_id}: factory used {config.agent_type} but "
                f"capability matcher assigned {expected}; using {expected}"
            )
            config = config.model_copy(update={"agent_type": expected})

        template = AGENT_TEMPLATES[config.agent_type]
        permitted = set(template.permitted_tools)
        removed = [t for t in config.allowed_tools if t not in permitted]

        if removed:
            warnings.append(
                f"task {config.task_id}: {config.agent_type} may not use "
                f"{removed}; removed"
            )

        iterations = min(max(config.max_iterations, 1), MAX_AGENT_ITERATIONS)

        checked.append(config.model_copy(update={
            "allowed_tools": [t for t in config.allowed_tools if t in permitted],
            "max_iterations": iterations,
        }))

    return checked, warnings


def agent_factory(state: ObjectiveState) -> ObjectiveState:

    tasks = state.get("tasks") or []
    assignments = state.get("agent_assignments") or []

    messages = [
        SystemMessage(content="""
You are the agent factory of an autonomous AI organization.

Every task already has an agent type assigned to it. Your job is to configure
the agent instance that will actually execute each task.

For each task produce:
- system_prompt: instructions for THIS agent on THIS task. State what it must
  produce and what a good result looks like. Write it as instructions to the
  agent, not as a description of the agent.
- allowed_tools: the tools this agent needs, chosen ONLY from the tools listed
  as available to its agent type. Grant the fewest tools that can do the job;
  a task needing no external information should get none.
- max_iterations: how many reasoning/tool steps the task warrants, 1 to 8.
  Simple writing tasks need 1-2; open-ended research needs 5-8.

Also report unmet_capabilities: any capability a task requires that none of the
available tools can provide. Be specific and only list genuine blockers.

Produce exactly one config per task, in task_id order. Do not invent tasks.

Do not execute the tasks. Only configure the agents.
"""),

        HumanMessage(content=f"""
Objective:
{state["message"]}

Goal:
{state.get("goal")}

Tasks and their assigned agents:
{format_assignments(tasks, assignments)}
""")
    ]

    result = invoke_with_retry(agent_factory_llm, messages)
    configs, warnings = enforce_templates(result.configs, assignments)

    task_ids = {t.task_id for t in tasks}
    configured = [c.task_id for c in configs]

    missing = sorted(task_ids - set(configured))
    if missing:
        warnings.append(f"no agent configured for task(s): {missing}")

    unknown = sorted(set(configured) - task_ids)
    if unknown:
        warnings.append(f"config for unknown task(s): {unknown}")

    duplicates = sorted({i for i in configured if configured.count(i) > 1})
    if duplicates:
        warnings.append(f"more than one config for task(s): {duplicates}")

    print(f"\nAGENTS CONFIGURED: {len(configs)}")
    for config in configs:
        tools = ", ".join(config.allowed_tools) or "none"
        print(f"  [{config.task_id}] {config.agent_type} "
              f"(tools: {tools}, max_iter: {config.max_iterations})")
    for capability in result.unmet_capabilities:
        print(f"  UNMET CAPABILITY: {capability}")
    for warning in warnings:
        print(f"  WARNING: {warning}")

    return {
        "agent_configs": configs,
        "unmet_capabilities": result.unmet_capabilities,
        "config_warnings": warnings,
    }


# Execution is the high-volume stage: one agent run per task, each with several
# tool round-trips. Run it on the smaller model and keep the 120b for the
# planning and judgement stages, so a full run fits the 8000 tokens/minute cap.
EXEC_MODEL = os.environ.get("GROQ_EXEC_MODEL", "openai/gpt-oss-120b")

exec_llm = ChatGroq(
    model=EXEC_MODEL,
    api_key=GROQ_API_KEY,
    max_tokens=1500,
)

MAX_RETRIES = 4
# Groq answers a per-minute limit with a retry-after of a few seconds, but a
# daily-quota rejection asks for minutes. Sleeping through those stalls the
# whole pipeline with nothing on screen, so treat a long wait as fatal for
# the task and let the evaluator decide what to do about it.
MAX_RETRY_WAIT_SECONDS = 30
MAX_DEPENDENCY_CHARS = 1200
MAX_RESULT_CHARS = 4000

# Appended to every agent's system prompt. Without an explicit budget these
# models keep searching for a fact they cannot find and burn through the step
# limit instead of answering with what they have.
STOP_DIRECTIVE = """

Work efficiently. Use at most 3 tool calls in total. As soon as you have enough
to answer, stop calling tools and write your final answer. If you still cannot
find something after 3 tool calls, write your best answer from what you did
find and state plainly what you could not confirm. Never repeat a tool call you
have already made."""

# Groq rejects malformed tool calls with a 400 rather than letting the agent
# recover, and these models emit one perhaps a third of the time. Both this and
# rate limiting are transient: the same call usually succeeds on a retry.
TRANSIENT_MARKERS = (
    "rate_limit",
    "429",
    "tool_use_failed",
    "tool call validation failed",
    # These models sometimes echo the JSON schema back instead of an instance
    # of it. It is a one-off generation failure, not a schema problem, so the
    # same call usually parses on a retry.
    "failed to parse",
    "validation error",
)


def _is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in TRANSIENT_MARKERS)


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Prefer Groq's own retry-after; otherwise back off exponentially."""

    response = getattr(exc, "response", None)
    if response is not None:
        header = response.headers.get("retry-after")
        if header:
            try:
                return float(header)
            except ValueError:
                pass
    return float(2 ** attempt)


class QuotaExhausted(RuntimeError):
    """Raised when the wait Groq is asking for is too long to sit through."""


def invoke_with_retry(runnable, payload):
    """Invoke a plain runnable, retrying the same transient failures."""

    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES):
        try:
            return runnable.invoke(payload)
        except Exception as exc:
            last_error = exc
            if not _is_transient(exc):
                raise
            delay = _retry_delay(exc, attempt)
            if delay > MAX_RETRY_WAIT_SECONDS:
                raise QuotaExhausted(
                    f"Groq asked us to wait {delay:.0f}s. Original error: {exc}"
                ) from exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(delay)

    raise last_error


def run_agent(agent, payload, recursion_limit: int):
    """Run an agent, retrying transient failures and salvaging partial work.

    Streams rather than invokes so that when the agent exhausts its step budget
    we still hold its last state and can keep whatever it produced, instead of
    throwing away several tool calls' worth of work.

    Returns (final_state, note). note is None on a clean finish.
    """

    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES):
        state = None
        try:
            for chunk in agent.stream(
                payload,
                config={"recursion_limit": recursion_limit},
                stream_mode="values",
            ):
                state = chunk
            return state, None

        except GraphRecursionError:
            return state, "stopped at step limit; partial result"

        except Exception as exc:
            last_error = exc
            if not _is_transient(exc):
                raise
            delay = _retry_delay(exc, attempt)
            if delay > MAX_RETRY_WAIT_SECONDS:
                raise QuotaExhausted(
                    f"Groq asked us to wait {delay:.0f}s, which is a quota "
                    f"limit rather than a burst. Original error: {exc}"
                ) from exc

            if attempt < MAX_RETRIES - 1:
                print(f"      transient error, retrying in {delay:.1f}s "
                      f"(attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(delay)

    raise last_error


def scoped_context(
    task: Task,
    objective: str,
    results: dict[int, TaskResult],
) -> str:
    """Build the prompt for one task.

    Deliberately narrow: the objective, this task, and the output of this
    task's *declared dependencies only*. Passing every prior result to every
    task makes context grow quadratically and would exhaust the per-minute
    token budget within a handful of tasks.
    """

    lines = [
        f"Overall objective (for context only):\n{objective}",
        "",
        f"YOUR TASK: {task.name}",
        f"{task.description}",
        "",
        f"This task is complete when: {task.acceptance_criteria}",
    ]

    upstream = [results[d] for d in task.dependencies if d in results]
    if upstream:
        lines += ["", "Results from the tasks this one depends on:"]
        for result in upstream:
            lines.append(f"\n--- task {result.task_id} ({result.status}) ---")
            lines.append(result.output[:MAX_DEPENDENCY_CHARS])

    lines += ["", "Produce the actual deliverable for your task, not a plan for it."]

    return "\n".join(lines)


def _final_text(messages) -> str:
    """Last assistant message that actually carried text."""

    for message in reversed(messages or []):
        if isinstance(message, AIMessage) and isinstance(message.content, str):
            if message.content.strip():
                return message.content
    return ""


def force_final_answer(task: Task, messages) -> str:
    """Make the agent commit to an answer after it ran out of tool budget.

    An agent that exhausts its step limit ends on a tool call, so there is no
    assistant text to keep even though it may have gathered plenty. Replay what
    the tools returned as plain text -- not as a message sequence, which would
    have to satisfy tool-call pairing rules -- and ask for the deliverable with
    no tools available, so the only thing it can do is answer.
    """

    gathered = []
    for message in messages or []:
        if isinstance(message, ToolMessage) and message.content:
            gathered.append(f"--- {message.name} ---\n{str(message.content)[:MAX_DEPENDENCY_CHARS]}")

    if not gathered:
        return ""

    prompt = f"""You ran out of tool budget while working on this task:

{task.name}: {task.description}

This task is complete when: {task.acceptance_criteria}

Here is everything your tools returned:

{chr(10).join(gathered)}

Write the final deliverable now, using only what is above. State plainly
anything you could not confirm. Do not ask for more searches."""

    try:
        response = invoke_with_retry(exec_llm, [HumanMessage(content=prompt)])
    except Exception as exc:
        print(f"      could not force a final answer: {type(exc).__name__}")
        return ""

    return response.content if isinstance(response.content, str) else ""


def executor(state: ObjectiveState) -> ObjectiveState:

    tasks = state.get("tasks") or []
    configs = {c.task_id: c for c in state.get("agent_configs") or []}
    by_id = {t.task_id: t for t in tasks}
    objective = state["message"]

    order, cyclic = topological_order(tasks)
    warnings: list[str] = []

    if cyclic:
        warnings.append(f"skipped task(s) in a dependency cycle: {cyclic}")

    # On a retry_tasks loop the successful work is still valid, and re-running
    # it wastes the token budget that made the retry necessary. replan() clears
    # this for the loops where the tasks themselves changed.
    results: dict[int, TaskResult] = {
        r.task_id: r
        for r in state.get("task_results") or []
        if r.status == "success" and r.task_id in by_id
    }

    todo = [i for i in order if i not in results]
    if results:
        print(f"\nEXECUTING {len(todo)} TASKS "
              f"({len(results)} already succeeded, kept)")
    else:
        print(f"\nEXECUTING {len(todo)} TASKS")

    for task_id in todo:
        task = by_id[task_id]
        config = configs.get(task_id)

        if config is None:
            warnings.append(f"task {task_id} has no agent config; skipped")
            results[task_id] = TaskResult(
                task_id=task_id, status="skipped",
                output="", error="no agent config",
            )
            continue

        # A task whose dependency failed has no valid input. Running it anyway
        # produces confident nonsense built on nothing.
        blocked = [
            d for d in task.dependencies
            if d in results and results[d].status != "success"
        ]
        if blocked:
            print(f"  [{task_id}] {task.name} -- SKIPPED (depends on {blocked})")
            results[task_id] = TaskResult(
                task_id=task_id, status="skipped",
                output="", error=f"upstream task(s) {blocked} did not succeed",
            )
            continue

        tools = [TOOL_REGISTRY[name] for name in config.allowed_tools]
        print(f"  [{task_id}] {task.name} ({config.agent_type}, {len(tools)} tool(s))")

        try:
            prompt = scoped_context(task, objective, results)

            if tools:
                agent = create_agent(
                    exec_llm,
                    tools,
                    system_prompt=config.system_prompt + STOP_DIRECTIVE,
                )
                final_state, note = run_agent(
                    agent,
                    {"messages": [HumanMessage(content=prompt)]},
                    # Each ReAct turn costs an agent step plus a tool step.
                    recursion_limit=config.max_iterations * 2 + 1,
                )
            else:
                # A toolless agent must not go through create_agent: it binds
                # tool_choice="none", and these models still emit a tool call
                # anyway, which Groq rejects with "Tool choice is none, but
                # model called a tool". A plain completion is also cheaper.
                response = invoke_with_retry(exec_llm, [
                    SystemMessage(content=config.system_prompt),
                    HumanMessage(content=prompt),
                ])
                final_state, note = {"messages": [response]}, None

            messages = (final_state or {}).get("messages", [])
            output = _final_text(messages)
            tools_used = [
                call["name"]
                for message in messages
                for call in getattr(message, "tool_calls", None) or []
            ]

            if not output and note:
                output = force_final_answer(task, messages)
                if output:
                    note = "step limit hit; answered from partial findings"

            if not output:
                raise RuntimeError(note or "agent produced no output")

            if note:
                warnings.append(f"task {task_id}: {note}")

            results[task_id] = TaskResult(
                task_id=task_id, status="success",
                output=output[:MAX_RESULT_CHARS], tools_used=tools_used,
            )
            print(f"      done ({len(output)} chars"
                  f"{', tools: ' + ', '.join(tools_used) if tools_used else ''}"
                  f"{'; ' + note if note else ''})")

        except Exception as exc:
            print(f"      FAILED: {type(exc).__name__}: {str(exc)[:120]}")
            warnings.append(f"task {task_id} failed: {type(exc).__name__}")
            results[task_id] = TaskResult(
                task_id=task_id, status="failed",
                output="", error=f"{type(exc).__name__}: {exc}"[:500],
            )

    for task_id in cyclic:
        results[task_id] = TaskResult(
            task_id=task_id, status="skipped",
            output="", error="task is part of a dependency cycle",
        )

    ordered_results = [results[i] for i in sorted(results)]
    counts = {s: sum(1 for r in ordered_results if r.status == s)
              for s in ("success", "failed", "skipped")}
    print(f"  -> {counts['success']} succeeded, {counts['failed']} failed, "
          f"{counts['skipped']} skipped")

    return {
        "task_results": ordered_results,
        "execution_warnings": warnings,
    }


evaluator_llm = llm.with_structured_output(
    Evaluation,
    method="json_schema"
)

MAX_REPLAN_ATTEMPTS = 2
MAX_EVAL_OUTPUT_CHARS = 800


def format_results(tasks: list[Task], results: list[TaskResult]) -> str:
    """Pair each result with the criteria it is supposed to satisfy."""

    by_id = {t.task_id: t for t in tasks}
    lines = []

    for result in results:
        task = by_id.get(result.task_id)
        lines.append(f"\n--- Task {result.task_id}: {task.name if task else '?'} ---")
        lines.append(f"status: {result.status}")
        if task:
            lines.append(f"acceptance criteria: {task.acceptance_criteria}")
        if result.error:
            lines.append(f"error: {result.error}")
        if result.output:
            lines.append(f"output:\n{result.output[:MAX_EVAL_OUTPUT_CHARS]}")

    return "\n".join(lines)


def evaluator(state: ObjectiveState) -> ObjectiveState:

    tasks = state.get("tasks") or []
    results = state.get("task_results") or []

    messages = [
        SystemMessage(content="""
You are the evaluation component of an autonomous AI organization.

Judge the work that was actually produced. For each task, decide whether its
output meets that task's stated acceptance criteria. Then decide whether the
objective's success metric has been met overall.

Judge against the criteria as written. Do not invent new standards after the
fact, and do not pass a task because the attempt was reasonable.

A task with status "failed" or "skipped" has not passed.

Then recommend exactly one action:
- accept: the objective is met, or is met closely enough to deliver.
- retry_tasks: the tasks were right but some outputs were poor or missing.
  Use this when re-running the same work would plausibly succeed.
- replan_tasks: the strategy is right but the tasks were wrong, badly scoped,
  or missing something the objective needs.
- replan_strategy: the whole approach was wrong and needs rethinking.

Prefer the least disruptive action that could fix the problem. If most tasks
passed and the objective is substantially met, accept.

Return only the structured Evaluation result.
"""),

        HumanMessage(content=f"""
Objective:
{state["message"]}

Goal:
{state.get("goal")}

Success metric:
{state.get("success_metric")}

Results:
{format_results(tasks, results)}
""")
    ]

    result = invoke_with_retry(evaluator_llm, messages)

    passed = sum(1 for e in result.task_evaluations if e.passed)
    print(f"\nEVALUATION: {passed}/{len(result.task_evaluations)} tasks passed")
    print(f"  overall success: {result.overall_success}")
    print(f"  recommended action: {result.recommended_action}")
    if result.failure_summary:
        print(f"  {result.failure_summary}")

    return {
        "evaluation": result,
    }


def route_after_evaluation(state: ObjectiveState) -> str:
    """Accept the work, or send it back round the loop.

    This is the only cycle in the graph, so the attempt guard is what keeps a
    never-satisfied evaluator from looping until LangGraph's recursion limit.
    """

    evaluation = state.get("evaluation")

    if evaluation is None or evaluation.overall_success:
        return "accept"

    if evaluation.recommended_action == "accept":
        return "accept"

    attempts = state.get("replan_attempts", 0)
    if attempts >= MAX_REPLAN_ATTEMPTS:
        print(f"\nStill not successful after {MAX_REPLAN_ATTEMPTS} replan "
              "attempt(s) - delivering partial results.")
        return "accept"

    return "replan"


def replan(state: ObjectiveState) -> ObjectiveState:
    """Count the trip round the loop, so the guard above can end it."""

    attempts = state.get("replan_attempts", 0) + 1
    evaluation = state["evaluation"]

    print(f"\nREPLANNING: {evaluation.recommended_action} "
          f"[attempt {attempts}/{MAX_REPLAN_ATTEMPTS}]")

    update: ObjectiveState = {"replan_attempts": attempts}

    if evaluation.recommended_action == "retry_tasks":
        # "Executed without raising" and "met its acceptance criteria" are two
        # different things. A task can finish with status success and still be
        # judged a failure here, so retry must be driven by the evaluator's
        # verdict -- otherwise nothing is re-run and the loop spins until the
        # attempt guard stops it.
        rejected = {
            e.task_id for e in evaluation.task_evaluations if not e.passed
        }
        update["task_results"] = [
            r for r in state.get("task_results") or []
            if r.task_id not in rejected
        ]
        print(f"  re-running {len(rejected)} task(s) the evaluator rejected")
    else:
        # The other two actions rewrite the task list, which makes old results
        # meaningless -- and worse, they would be matched by task_id to
        # whatever different task now carries that number.
        update["task_results"] = []

    return update


def route_replan_destination(state: ObjectiveState) -> str:
    """Send the work back to the stage that can actually fix it."""

    return {
        "retry_tasks": "executor",
        "replan_tasks": "task_decomposer",
        "replan_strategy": "planner",
    }[state["evaluation"].recommended_action]


# Every successful task's output is fed back in a single synthesis prompt, so
# each one contributes a bounded slice rather than its full MAX_RESULT_CHARS.
# Ten tasks at MAX_RESULT_CHARS would be 40k characters in one call, which does
# not fit the 8000 tokens/minute this account allows.
MAX_SYNTHESIS_CHARS_PER_TASK = 1500


def format_findings(tasks: list[Task], results: list[TaskResult]) -> str:
    """Render the successful work as the material to write the answer from."""

    by_id = {t.task_id: t for t in tasks}
    lines = []

    for result in results:
        if result.status != "success" or not result.output:
            continue

        task = by_id.get(result.task_id)
        lines.append(f"\n--- Finding from task {result.task_id}: "
                     f"{task.name if task else '?'} ---")
        if task:
            lines.append(f"this task was asked to: {task.description}")
        lines.append(result.output[:MAX_SYNTHESIS_CHARS_PER_TASK])

    return "\n".join(lines)


def collect_caveats(state: ObjectiveState) -> list[str]:
    """Everything the reader should distrust, gathered without asking a model.

    These are facts the pipeline already recorded -- which tasks failed, what
    the evaluator objected to, which capabilities no tool could cover -- so
    they are assembled here rather than trusted to the synthesiser to
    remember. A caveat the model forgets is a caveat the human never sees.
    """

    caveats: list[str] = []

    tasks = {t.task_id: t for t in state.get("tasks") or []}
    for result in state.get("task_results") or []:
        if result.status == "success":
            continue
        task = tasks.get(result.task_id)
        name = task.name if task else f"task {result.task_id}"
        reason = result.error or "no output"
        caveats.append(f"{name} {result.status}: {reason}")

    evaluation = state.get("evaluation")
    if evaluation is not None:
        if not evaluation.overall_success and evaluation.failure_summary:
            caveats.append(f"evaluator: {evaluation.failure_summary}")

        for task_evaluation in evaluation.task_evaluations:
            if task_evaluation.passed:
                continue
            task = tasks.get(task_evaluation.task_id)
            name = task.name if task else f"task {task_evaluation.task_id}"
            caveats.append(
                f"{name} did not meet its acceptance criteria: "
                f"{task_evaluation.reasoning}"
            )

    for capability in state.get("unmet_capabilities") or []:
        caveats.append(f"no available tool provides: {capability}")

    if state.get("clarification_rounds") and not state.get(
        "is_sufficiently_defined"
    ):
        caveats.append(
            "the objective was still ambiguous when planning began; "
            "assumptions were made"
        )

    for key in ("task_graph_warnings", "assignment_warnings",
                "config_warnings", "execution_warnings"):
        for warning in state.get(key) or []:
            caveats.append(warning)

    # The same problem is often recorded by more than one stage.
    return list(dict.fromkeys(caveats))


def render_output(answer: str, caveats: list[str]) -> str:
    """Attach the caveats to the answer as one deliverable."""

    if not caveats:
        return answer

    lines = [answer, "", "---", "", "Caveats and gaps:"]
    lines += [f"- {c}" for c in caveats]
    return "\n".join(lines)


def synthesizer(state: ObjectiveState) -> ObjectiveState:
    """Write the answer the human actually asked for.

    Everything upstream produces machinery -- a plan, agent configs, one
    result per task. Without this stage the deliverable is a state dump and
    the human is left to do the assembly themselves.

    This runs as a plain completion rather than through structured output: the
    deliverable is prose, and a json_schema call would both cap it at the
    schema's shape and reintroduce the constrained-decoding failures noted at
    the top of this file.
    """

    tasks = state.get("tasks") or []
    results = state.get("task_results") or []
    caveats = collect_caveats(state)

    findings = format_findings(tasks, results)

    if not findings.strip():
        # Nothing succeeded. Saying so plainly beats asking a model to write
        # an answer with no material, which it will happily invent.
        print("\nSYNTHESIS: no successful task output to synthesise")
        answer = (
            "This run did not produce a usable answer: no task completed "
            "successfully. The reasons are listed below."
        )
        output = render_output(answer, caveats)
        return {"final_output": output, "delivery_caveats": caveats}

    messages = [
        SystemMessage(content="""
You are the synthesis component of an autonomous AI organization.

Several agents have each completed one piece of work towards a single
objective. Write the deliverable the human asked for, using their findings.

Rules:
- Answer the objective. Do not describe the process, the plan, or which agent
  found what. The human wants the result, not a report on the organization.
- Use only what the findings below actually contain. Do not add facts, figures,
  citations or URLs that do not appear in them.
- Where the findings conflict, say so and give the better-supported version.
- Keep every URL and citation that supports a claim you make.
- Match the format the objective asked for. If none was named, use short
  sections with headings.
- Do not append a caveats or limitations section; that is added separately.

Write the deliverable and nothing else.
"""),

        HumanMessage(content=f"""
Objective:
{state["message"]}

Goal:
{state.get("goal")}

Success metric:
{state.get("success_metric")}

Findings:
{findings}
""")
    ]

    try:
        response = invoke_with_retry(llm, messages)
        answer = response.content if isinstance(response.content, str) else ""
    except Exception as exc:
        # The findings themselves are still worth delivering, so fall back to
        # handing them over unsynthesised rather than losing the whole run.
        print(f"\nSYNTHESIS FAILED: {type(exc).__name__}: {str(exc)[:120]}")
        caveats.insert(
            0,
            f"synthesis failed ({type(exc).__name__}); raw task findings "
            "are shown instead of a written answer",
        )
        output = render_output(findings.strip(), caveats)
        return {"final_output": output, "delivery_caveats": caveats}

    if not answer.strip():
        caveats.insert(0, "synthesis produced no text; raw findings shown")
        answer = findings.strip()

    print(f"\nSYNTHESIS COMPLETE ({len(answer)} chars, "
          f"{len(caveats)} caveat(s))")

    return {
        "final_output": render_output(answer.strip(), caveats),
        "delivery_caveats": caveats,
    }
