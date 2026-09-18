"""The organization's graph, and the CLI that drives it."""

import argparse
import sys

from langgraph.graph import StateGraph, START, END
from main import (
    objective_analysis,
    ambiguity_check,
    ask_human,
    planner,
    route_after_ambiguity,
    task_decomposer,
    capability_matcher,
    agent_factory,
    executor,
    evaluator,
    replan,
    synthesizer,
    route_after_evaluation,
    route_replan_destination,
)
from states import ObjectiveState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

graph = StateGraph(ObjectiveState)

graph.add_node("objective_analysis", objective_analysis)
graph.add_node("ambiguity_check", ambiguity_check)
graph.add_node("ask_human", ask_human)

graph.add_node("planner", planner)
graph.add_node("task_decomposer", task_decomposer)
graph.add_node("capability_matcher", capability_matcher)
graph.add_node("agent_factory", agent_factory)
graph.add_node("executor", executor)
graph.add_node("evaluator", evaluator)
graph.add_node("replan", replan)
graph.add_node("synthesizer", synthesizer)

graph.add_edge(START, "objective_analysis")

graph.add_edge(
    "objective_analysis",
    "ambiguity_check"
)

graph.add_conditional_edges(
    "ambiguity_check",
    route_after_ambiguity,
    {
        "planner": "planner",
        "ask_human": "ask_human",
    }
)

graph.add_edge("planner", "task_decomposer")
graph.add_edge("task_decomposer", "capability_matcher")
graph.add_edge("capability_matcher", "agent_factory")
graph.add_edge("agent_factory", "executor")
graph.add_edge("executor", "evaluator")

# The only cycle in the graph. route_after_evaluation holds the attempt guard;
# replan counts the trip and route_replan_destination picks the stage that can
# actually fix what went wrong.
graph.add_conditional_edges(
    "evaluator",
    route_after_evaluation,
    {
        "accept": "synthesizer",
        "replan": "replan",
    }
)

graph.add_conditional_edges(
    "replan",
    route_replan_destination,
    {
        "executor": "executor",
        "task_decomposer": "task_decomposer",
        "planner": "planner",
    }
)

# Accepting the work is not the same as delivering it: the synthesiser turns
# the per-task results into the answer the human asked for. Partial runs land
# here too, by way of the attempt guard, and deliver what they have.
graph.add_edge("synthesizer", END)

# Re-analyse the objective with the clarification folded in, instead of going
# straight to the planner and throwing the human's answer away.
graph.add_edge("ask_human", "objective_analysis")

app = graph.compile(checkpointer=MemorySaver())


def run(message: str, thread_id: str = "1") -> ObjectiveState:
    """Run the graph, answering any clarification interrupts from stdin."""

    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"message": message}, config=config)

    # interrupt() pauses the graph; it only continues once we invoke again
    # with Command(resume=...).
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value

        print("\nI need more information before planning:")
        print(payload["question"])

        answer = input("\nYour answer: ")
        result = app.invoke(Command(resume=answer), config=config)

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Give an autonomous AI organization an objective. It analyses the "
            "objective, asks for clarification if it needs it, plans, builds "
            "the agents it needs, executes, judges its own work, and delivers "
            "an answer."
        )
    )
    parser.add_argument(
        "objective",
        nargs="*",
        help="the objective, in plain English. Omit it to be prompted.",
    )
    parser.add_argument(
        "--thread-id",
        default="1",
        help="checkpoint thread id (default: 1)",
    )
    parser.add_argument(
        "--mermaid",
        action="store_true",
        help="print the graph as a mermaid diagram and exit",
    )
    args = parser.parse_args()

    if args.mermaid:
        print(app.get_graph().draw_mermaid())
        return 0

    objective = " ".join(args.objective).strip()
    if not objective:
        objective = input("What is the objective? ").strip()

    if not objective:
        print("No objective given.", file=sys.stderr)
        return 2

    try:
        final_state = run(objective, thread_id=args.thread_id)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130

    print()
    print("=" * 72)
    print("DELIVERABLE")
    print("=" * 72)
    print()
    print(final_state.get("final_output") or "(the run produced no output)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
