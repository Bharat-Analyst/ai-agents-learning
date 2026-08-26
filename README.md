# AI Agents — Learning

A small LangChain **ReAct agent** built while learning how tool-using agents work.

The agent reasons in a Thought → Action → Observation loop, deciding on its own which
tool to call for a given question and chaining several tools together when it needs to.

## Tools

| Tool | What it does |
|---|---|
| `TavilySearchResults` | General web search (2 results per query) |
| `get_weather(city)` | Current temperature, humidity, conditions and local time via WeatherStack |
| `get_news(topic)` | 5 most recent English-language articles on a topic via NewsAPI |

## How it fits together

- `create_react_agent` binds the LLM, the ReAct prompt, and the tool descriptions into a
  unit that **decides** the next step.
- `AgentExecutor` is the runtime that **does** it — parses the chosen action, runs the
  Python function, feeds the result back, and repeats until a Final Answer appears.
- Each tool's docstring is not a comment: it is the description the model uses to decide
  when that tool applies.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
python tuts.py
```

Keys needed: [Tavily](https://tavily.com), [Groq](https://console.groq.com),
[WeatherStack](https://weatherstack.com), [NewsAPI](https://newsapi.org).
