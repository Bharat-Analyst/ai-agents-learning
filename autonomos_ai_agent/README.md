# Autonomous AI Organization

Give it an objective in plain English. It works out what you actually asked
for, plans an approach, decomposes the plan into tasks, decides what kind of
agent each task needs, **builds those agents**, runs them, judges its own
output against the criteria it set itself, and loops back if the work is not
good enough.

The point of the design is that nothing about the agents is hardcoded per
objective. The task list, the agent types, their system prompts and their
tool permissions are all decided at runtime by the graph.

```bash
python graph.py "Compare the three main approaches to RAG evaluation and recommend one for a small team"
```

## The graph

```
                 ┌──────────────────────────────────────────┐
                 │                                          │
START → objective_analysis → ambiguity_check → ask_human ────┘
                                    │  (sufficiently defined)
                                    ▼
                                 planner
                                    ▼
                             task_decomposer ◄────────┐
                                    ▼                 │
                            capability_matcher        │
                                    ▼                 │
                              agent_factory           │
                                    ▼                 │
                                executor ◄────────┐   │
                                    ▼             │   │
                               evaluator          │   │
                            ┌───────┴───────┐     │   │
                        (accept)        (replan) ─┴───┘
                            ▼
                       synthesizer → END
```

`python graph.py --mermaid` prints the real thing.

| Stage | What it does |
|---|---|
| `objective_analysis` | Pulls goal, context, success metric, constraints and ambiguities out of the request |
| `ambiguity_check` | Decides whether there is enough to plan with |
| `ask_human` | Interrupts the graph and asks for exactly what is missing, up to `MAX_CLARIFICATION_ROUNDS` |
| `planner` | Produces a strategy, high-level steps, assumptions and risks |
| `task_decomposer` | Turns steps into executable tasks with dependencies and acceptance criteria |
| `capability_matcher` | Picks an agent type per task from the registry |
| `agent_factory` | Writes each agent's system prompt and grants its tools |
| `executor` | Runs each agent in dependency order, feeding upstream results downstream |
| `evaluator` | Judges every result against its own acceptance criteria |
| `replan` | Retries tasks, re-decomposes, or rethinks the strategy |
| `synthesizer` | Writes the deliverable from the findings, with caveats attached |

## Design decisions worth knowing

**Structured output everywhere, by constrained decoding.** Every planning
stage uses `with_structured_output(..., method="json_schema")`. The default
`function_calling` method lets the model hand back `"False"` for a bool, which
Groq then rejects; constrained decoding makes the schema a guarantee.

**The registries are `Literal` types.** `AgentType` and `ToolName` in
`structured_llm_output.py` are closed sets, so the matcher cannot invent an
agent with no implementation behind it and the factory cannot assign a tool
that does not exist.

**Templates are a permission boundary, not a suggestion.** The `Literal`
guarantees a tool *exists*; `AGENT_TEMPLATES` decides whether this agent type
may *hold* it. `enforce_templates` strips anything over-permissive before the
executor ever sees it, so a `writing_agent` cannot be handed a scraper.

**Failure is routed, not swallowed.** A task whose dependency failed is
skipped rather than run on nothing — an agent given no input produces
confident nonsense. Cycles are detected before execution. Groq's transient
400s and rate limits are retried; a daily-quota rejection is fatal for that
task and left for the evaluator to weigh.

**Caveats are assembled in Python, not asked for.** `collect_caveats` builds
the limitations section from what the pipeline recorded — failed tasks,
rejected criteria, unmet capabilities, warnings from every stage. A caveat the
model forgets to mention is a caveat the human never sees.

**The calculator does not use `eval`.** It walks the AST with an explicit node
whitelist, so a model-generated expression cannot reach `__import__` or any
attribute of any object. There is an exponent cap, because `9**9**9` hangs the
process.

**Both loops are bounded.** Clarification stops after
`MAX_CLARIFICATION_ROUNDS` and plans anyway; replanning stops after
`MAX_REPLAN_ATTEMPTS` and delivers partial results. Neither can spin until
LangGraph's recursion limit.

## Files

| File | |
|---|---|
| `main.py` | Every node, router and helper |
| `graph.py` | Graph wiring and the CLI |
| `states.py` | The `ObjectiveState` passed between nodes |
| `structured_llm_output.py` | Pydantic schemas and the two registries |
| `agent_templates.py` | Base persona and permitted tools per agent type |
| `tools.py` | `web_search`, `scrape_url`, `calculator` |
| `tests/test_helpers.py` | Tests for everything that does not call a model |

## Running it

Needs `CHAT_GROQ_KEY` and `TAVILY_API_KEY` in the repo-root `.env`. From the
repo root:

```bash
pip install -r requirements.txt
cp .env.example .env    # then fill in your keys
```

Then:

```bash
cd autonomos_ai_agent
python graph.py "your objective here"   # or omit it and be prompted
python graph.py --mermaid               # print the graph
python tests/test_helpers.py            # or: pytest tests
```

## Known limits

- **Tasks run sequentially** even where the dependency graph would allow
  parallelism. This is deliberate: one agent run per task with several tool
  round-trips each already presses against a free Groq account's 8000
  tokens/minute, and the output caps throughout (`MAX_TOOL_OUTPUT_CHARS`,
  `MAX_RESULT_CHARS`, `MAX_SYNTHESIS_CHARS_PER_TASK`) exist for the same
  reason.
- **Checkpoints are in memory.** `MemorySaver` means a run interrupted for
  clarification cannot be resumed after the process exits. A
  `SqliteSaver` would fix it.
- **Three tools.** Everything the organization can do, it does through
  `web_search`, `scrape_url` and `calculator`. Tasks needing anything else are
  reported as unmet capabilities rather than faked.
