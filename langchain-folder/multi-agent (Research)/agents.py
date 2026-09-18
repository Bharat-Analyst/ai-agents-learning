from langchain.agents import create_agent
from tools import scrape_url, web_search
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

CHAT_GROQ_KEY = os.getenv("CHAT_GROQ_KEY")
if not CHAT_GROQ_KEY:
    raise RuntimeError("CHAT_GROQ_KEY is not set. Add it to your .env file.")

llm = ChatGroq(
    api_key=CHAT_GROQ_KEY,
    model="qwen/qwen3.6-27b",
    # qwen is a reasoning model. Left on, its chain of thought either pollutes the
    # text or eats the whole 2048-token completion budget, leaving empty content.
    reasoning_effort="none",
    max_tokens=2500,
    # the free tier is rate limited (8k tokens/min), so back off and retry on 429
    max_retries=5,
)

def finder_agent():
    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=(
            "You are a research finder. Use the web_search tool to gather recent, "
            "reliable information. In your final answer, summarise the findings and "
            "ALWAYS list every source URL you saw, one per line, under a 'URLs:' heading."
        ),
    )

def scraper_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=(
            "You are a research reader. Pick the single most relevant URL from the "
            "material you are given and call the scrape_url tool on it. Then report the "
            "key detailed content you extracted, and state which URL it came from."
        ),
    )

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()
