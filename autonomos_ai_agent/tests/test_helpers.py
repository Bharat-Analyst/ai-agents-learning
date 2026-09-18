"""Tests for the parts of the pipeline that do not call a model.

The dependency ordering, the graph validation, the template clamp, the
calculator's AST whitelist and the caveat collection are all pure functions,
so they can be checked without spending a token or needing a live API key.

Run them with `pytest tests` or, with no pytest installed, `python
tests/test_helpers.py`.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# main.py refuses to import without a key, and constructing ChatGroq with a
# fake one makes no network call.
os.environ.setdefault("CHAT_GROQ_KEY", "test-key-not-used")

from main import (  # noqa: E402
    MAX_AGENT_ITERATIONS,
    collect_caveats,
    enforce_templates,
    render_output,
    topological_order,
    validate_task_graph,
)
from structured_llm_output import (  # noqa: E402
    AgentAssignment,
    AgentConfig,
    Evaluation,
    Task,
    TaskEvaluation,
    TaskResult,
)
from tools import calculator  # noqa: E402


def make_task(task_id: int, dependencies: list[int] | None = None) -> Task:
    return Task(
        task_id=task_id,
        plan_step_id=task_id,
        name=f"task {task_id}",
        description="do the thing",
        required_capability="web_search",
        dependencies=dependencies or [],
        acceptance_criteria="the thing is done",
    )


# --- topological_order -----------------------------------------------------

def test_order_respects_dependencies():
    tasks = [make_task(1, [2]), make_task(2), make_task(3, [1])]
    order, cyclic = topological_order(tasks)
    assert order == [2, 1, 3]
    assert cyclic == []


def test_order_is_deterministic_among_independent_tasks():
    tasks = [make_task(3), make_task(1), make_task(2)]
    assert topological_order(tasks)[0] == [1, 2, 3]


def test_cycle_is_reported_not_ordered():
    tasks = [make_task(1, [2]), make_task(2, [1]), make_task(3)]
    order, cyclic = topological_order(tasks)
    assert order == [3]
    assert cyclic == [1, 2]


def test_dependency_on_unknown_task_is_ignored_for_ordering():
    # validate_task_graph warns about it; the executor must still run.
    order, cyclic = topological_order([make_task(1, [99])])
    assert order == [1]
    assert cyclic == []


# --- validate_task_graph ---------------------------------------------------

def test_valid_graph_has_no_warnings():
    assert validate_task_graph([make_task(1), make_task(2, [1])]) == []


def test_dangling_duplicate_self_and_cycle_are_caught():
    assert any("unknown" in w for w in validate_task_graph([make_task(1, [99])]))
    assert any("duplicate" in w
               for w in validate_task_graph([make_task(1), make_task(1)]))
    assert any("itself" in w for w in validate_task_graph([make_task(1, [1])]))
    assert any("cycle" in w for w in
               validate_task_graph([make_task(1, [2]), make_task(2, [1])]))


# --- enforce_templates -----------------------------------------------------

def make_config(task_id=1, agent_type="writing_agent", tools=None, iterations=5):
    return AgentConfig(
        task_id=task_id,
        agent_type=agent_type,
        system_prompt="write it",
        allowed_tools=tools if tools is not None else [],
        max_iterations=iterations,
    )


def test_tool_outside_the_template_is_stripped():
    # writing_agent is permitted web_search only.
    configs, warnings = enforce_templates(
        [make_config(tools=["web_search", "scrape_url"])],
        [AgentAssignment(task_id=1, agent_type="writing_agent", reasoning="x")],
    )
    assert configs[0].allowed_tools == ["web_search"]
    assert any("may not use" in w for w in warnings)


def test_factory_disagreeing_with_matcher_defers_to_the_matcher():
    configs, warnings = enforce_templates(
        [make_config(agent_type="coding_agent", tools=["scrape_url"])],
        [AgentAssignment(task_id=1, agent_type="writing_agent", reasoning="x")],
    )
    assert configs[0].agent_type == "writing_agent"
    # scrape_url was legal for coding_agent but not for writing_agent.
    assert configs[0].allowed_tools == []
    assert len(warnings) == 2


def test_iterations_are_clamped_to_a_sane_range():
    assignments = [AgentAssignment(task_id=1, agent_type="research_agent",
                                   reasoning="x")]
    high, _ = enforce_templates([make_config(iterations=999)], assignments)
    low, _ = enforce_templates([make_config(iterations=0)], assignments)
    assert high[0].max_iterations == MAX_AGENT_ITERATIONS
    assert low[0].max_iterations == 1


# --- calculator ------------------------------------------------------------

def test_arithmetic():
    assert calculator.invoke({"expression": "(10 + 5) * 2"}) == "30"
    assert calculator.invoke({"expression": "-4 + 2"}) == "-2"


def test_division_by_zero_is_a_message_not_a_crash():
    assert calculator.invoke({"expression": "1/0"}) == "Division by zero"


def test_code_execution_is_refused():
    for expression in (
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "(1).__class__",
        "[1, 2][0]",
        "9**9**9",
        "True + 1",
    ):
        assert calculator.invoke({"expression": expression}).startswith(
            "Invalid mathematical expression"
        ), expression


# --- collect_caveats / render_output ---------------------------------------

def test_failures_and_rejections_become_caveats():
    state = {
        "tasks": [make_task(1), make_task(2)],
        "task_results": [
            TaskResult(task_id=1, status="success", output="found it"),
            TaskResult(task_id=2, status="failed", output="",
                       error="RuntimeError: no output"),
        ],
        "evaluation": Evaluation(
            task_evaluations=[
                TaskEvaluation(task_id=1, passed=True, reasoning="fine"),
                TaskEvaluation(task_id=2, passed=False, reasoning="nothing here"),
            ],
            overall_success=False,
            failure_summary="task 2 produced nothing",
            recommended_action="accept",
        ),
        "unmet_capabilities": ["read a PDF"],
        "execution_warnings": ["task 2 failed: RuntimeError"],
    }

    caveats = collect_caveats(state)

    assert any("task 2 failed" in c for c in caveats)
    assert any("acceptance criteria" in c for c in caveats)
    assert any("read a PDF" in c for c in caveats)
    assert any("evaluator:" in c for c in caveats)
    # A clean task contributes nothing, and nothing is listed twice.
    assert not any("task 1" in c for c in caveats)
    assert len(caveats) == len(set(caveats))


def test_a_clean_run_has_no_caveats_and_no_caveat_section():
    state = {
        "tasks": [make_task(1)],
        "task_results": [TaskResult(task_id=1, status="success", output="ok")],
        "evaluation": Evaluation(
            task_evaluations=[TaskEvaluation(task_id=1, passed=True,
                                             reasoning="fine")],
            overall_success=True,
            recommended_action="accept",
        ),
    }

    assert collect_caveats(state) == []
    assert render_output("the answer", []) == "the answer"


def test_caveats_are_appended_to_the_answer():
    output = render_output("the answer", ["one", "two"])
    assert output.startswith("the answer")
    assert "- one" in output and "- two" in output


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = 0

    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL  {name}: {exc}")

    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
