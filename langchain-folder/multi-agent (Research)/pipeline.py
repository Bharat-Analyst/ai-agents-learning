from langchain_core.messages import ToolMessage

from agents import finder_agent, scraper_agent, writer_chain, critic_chain

LINE = "=" * 50


def _last_text(result: dict) -> str:
    """Pull the final assistant text out of an agent result.

    Content can come back as a plain string or as a list of content blocks
    (reasoning models), so normalise both into text.
    """
    content = result["messages"][-1].content

    if isinstance(content, str):
        return content

    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))

    return "\n".join(p for p in parts if p).strip()


def _tool_outputs(result: dict) -> str:
    """Raw text returned by the tools the agent called.

    The agent's own summary often drops the source URLs, so keep the raw
    search/scrape output around for the writer to cite.
    """
    return "\n\n".join(
        str(m.content) for m in result["messages"] if isinstance(m, ToolMessage)
    )


def run_research_pipeline(topic: str) -> dict:

    print("\n" + LINE)
    print("step 1 - search agent is working ...")
    print(LINE)

    state = {}

    search_result = finder_agent().invoke({
        "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
    })
    state["search_content"] = _last_text(search_result)
    state["search_raw"] = _tool_outputs(search_result)

    print("\n search result ", state["search_content"])

    print("\n" + LINE)
    print("step 2 - Reader agent is scraping top resources ...")
    print(LINE)

    reader_result = scraper_agent().invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}', "
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_raw'][:4000] or state['search_content'][:4000]}"
        )]
    })
    state["scraped_content"] = _last_text(reader_result)

    print("\n scraped result ", state["scraped_content"])

    print("\n" + LINE)
    print("step 3 - Writer is drafting the report ...")
    print(LINE)

    research_combined = (
        f"SEARCH RESULTS (raw, includes source URLs) : \n {state['search_raw']} \n\n"
        f"SEARCH SUMMARY : \n {state['search_content']} \n\n"
        f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\n Final Report\n", state["report"])

    print("\n" + LINE)
    print("step 4 - critic is reviewing the report ")
    print(LINE)

    state["feedback"] = critic_chain.invoke({
        "report": state["report"]
    })

    print("\n critic report \n", state["feedback"])
    return state
