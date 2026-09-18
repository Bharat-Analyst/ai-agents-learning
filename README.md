# AI Agents — Learning

Working through agent architectures with LangChain and LangGraph, from a single
tool-using agent up to an organization that builds its own agents at runtime.
Each folder is a step up in autonomy: who decides what happens next moves from
me, to the graph, to the model.

| Project | What it is | Who decides the next step |
|---|---|---|
| [`langraph-folder/`](langraph-folder) | LangGraph fundamentals — sequential, conditional, parallel and iterative workflows, and a blog writer | I wire the edges |
| [`langchain-folder/single-agent.py`](langchain-folder/single-agent.py) | A ReAct agent with web search, weather and news tools | The model picks tools, I fixed the loop |
| [`langchain-folder/multi-agent (Research)/`](langchain-folder/multi-agent%20(Research)) | A research pipeline: finder → scraper → writer → critic | I fixed the roles and the order |
| [`agentic-chatbot/`](agentic-chatbot) | A Streamlit chatbot with tools and SQLite-checkpointed threads | The model, within one fixed graph |
| [`autonomos_ai_agent/`](autonomos_ai_agent) | **An autonomous AI organization.** Plans, decomposes, builds its own agents, executes, judges its own work, replans | The graph decides the tasks, the agents, their prompts and their tools |

The last one is the interesting one — it has [its own
README](autonomos_ai_agent/README.md).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # then fill in your keys
```

Every project reads its keys from this single repo-root `.env`.

| Key | Needed by | Get it from |
|---|---|---|
| `CHAT_GROQ_KEY` | everything | [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | anything that searches | [tavily.com](https://tavily.com) |
| `WEATHER_API_KEY` | the ReAct agent only | [weatherstack.com](https://weatherstack.com) |
| `NEWS_API_KEY` | the ReAct agent only | [newsapi.org](https://newsapi.org) |

## Running things

```bash
# The autonomous organization
cd autonomos_ai_agent && python graph.py "your objective here"

# The ReAct agent
python "langchain-folder/single-agent.py"

# The research pipeline
cd "langchain-folder/multi-agent (Research)" && python main.py

# The chatbot
streamlit run agentic-chatbot/simple-agent-frontend.py

# Any of the LangGraph workflow examples
python langraph-folder/blog_writer.py
```

Models are Groq-hosted throughout. The newer code defaults to
`openai/gpt-oss-120b`; the earlier examples still name `qwen/qwen3.6-27b`,
which is a reasoning model and needs more output headroom than a free account
allows for the structured-output work — `autonomos_ai_agent/main.py` explains
that switch where it happens.
