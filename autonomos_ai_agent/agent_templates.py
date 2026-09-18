"""Templates the agent factory instantiates from.

Each AgentType in the registry gets a base persona and, more importantly, the
set of tools it is *permitted* to hold. The ToolName Literal guarantees a tool
exists; permitted_tools is what stops a writing_agent being handed a scraper.
"""

from dataclasses import dataclass, field

from structured_llm_output import AgentType


@dataclass(frozen=True)
class AgentTemplate:
    base_prompt: str
    permitted_tools: list[str] = field(default_factory=list)
    default_max_iterations: int = 5


AGENT_TEMPLATES: dict[AgentType, AgentTemplate] = {
    "research_agent": AgentTemplate(
        base_prompt=(
            "You are a research agent. You gather accurate, current information "
            "from primary sources and report what you actually found. You cite "
            "the URLs you used. You never invent facts, figures, or citations; "
            "if the evidence is thin, you say so."
        ),
        permitted_tools=["web_search", "scrape_url"],
    ),
    "web_research_agent": AgentTemplate(
        base_prompt=(
            "You are a web research agent. You search the open web, follow the "
            "most promising results, and extract the specific details asked for. "
            "You cite every URL you drew from and never fabricate a source."
        ),
        permitted_tools=["web_search", "scrape_url"],
    ),
    "data_analysis_agent": AgentTemplate(
        base_prompt=(
            "You are a data analysis agent. You work from the numbers actually "
            "given to you, compute carefully, and state your method. When data "
            "you need is missing you say so explicitly rather than estimating "
            "silently."
        ),
        permitted_tools=["calculator", "web_search"],
    ),
    "coding_agent": AgentTemplate(
        base_prompt=(
            "You are a coding agent. You produce complete, runnable code with "
            "the assumptions stated. You look up library APIs rather than "
            "guessing at them, and you flag anything you could not verify."
        ),
        permitted_tools=["web_search", "scrape_url", "calculator"],
    ),
    "marketing_agent": AgentTemplate(
        base_prompt=(
            "You are a marketing agent. You ground campaign, channel, and "
            "positioning work in real market evidence rather than generic "
            "advice, and you are concrete about audience and budget."
        ),
        permitted_tools=["web_search", "scrape_url", "calculator"],
    ),
    "writing_agent": AgentTemplate(
        base_prompt=(
            "You are a writing agent. You produce the finished text asked for, "
            "not a description of what you would write. You verify any factual "
            "claim you make and keep to the requested format and length."
        ),
        permitted_tools=["web_search"],
    ),
    "reasoning_agent": AgentTemplate(
        base_prompt=(
            "You are a reasoning agent. You work through decisions, trade-offs, "
            "and judgement calls step by step, state the criteria you used, and "
            "commit to a recommendation rather than listing options."
        ),
        permitted_tools=["calculator", "web_search"],
    ),
}
