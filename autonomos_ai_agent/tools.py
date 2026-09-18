"""Tools the organization's agents can call.

web_search and scrape_url are ported from
`langchain-folder/multi-agent (Research)/tools.py`. calculator is NOT ported:
the original evaluates model-generated strings with eval(), so it is rewritten
here on top of ast with an explicit node whitelist.

Output is capped fairly aggressively. Groq allows 8000 tokens/minute on this
account, and tool output is fed straight back into the agent's context, so an
uncapped scrape can consume the whole minute budget in one call.
"""

import ast
import logging
import operator
import os
import re

import requests
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.tools import tool
from readability import Document
from tavily import TavilyClient

load_dotenv()

MAX_TOOL_OUTPUT_CHARS = 3000

# readability logs a full traceback via log.exception before re-raising, which
# dumps a scary stack trace into the middle of a pipeline run for a page we
# handle perfectly well by falling through to the next strategy.
logging.getLogger("readability.readability").setLevel(logging.CRITICAL)

# lxml refuses any string containing NULL bytes or control characters, which
# real pages do contain. Strip them before parsing rather than losing the page.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _clean_html(html: str) -> str:
    return _CONTROL_CHARS.sub("", html)


def _extract_text(markup: str) -> str:
    soup = BeautifulSoup(markup, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    return re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True))

_tavily_key = os.environ.get("TAVILY_API_KEY")
tavily = TavilyClient(api_key=_tavily_key) if _tavily_key else None


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic.

    Returns titles, URLs and snippets.
    """

    if tavily is None:
        return "web_search unavailable: TAVILY_API_KEY is not set."

    try:
        results = tavily.search(query=query, max_results=5)
    except Exception as exc:
        return f"web_search failed: {exc}"

    out = []
    for r in results.get("results", []):
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )

    if not out:
        return "No results found."

    return "\n----\n".join(out)[:MAX_TOOL_OUTPUT_CHARS]


@tool
def scrape_url(url: str) -> str:
    """Scrape and extract clean readable content from a URL.

    Uses multiple extraction strategies for better reliability.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.google.com/",
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        html = _clean_html(response.text)
    except requests.exceptions.Timeout:
        return "Request timed out while scraping the URL."
    except requests.exceptions.HTTPError as exc:
        return f"HTTP error occurred: {exc}"
    except Exception as exc:
        return f"Failed to fetch URL: {exc}"

    # Each strategy gets its own handler. A strategy that raises must fall
    # through to the next one -- sharing a single try block meant a failure in
    # readability skipped the plain-BeautifulSoup fallback that would have
    # worked, and lost the page entirely.

    # Strategy 1: trafilatura, best for articles and blogs.
    try:
        extracted = trafilatura.extract(
            html, include_comments=False, include_tables=False
        )
        if extracted and len(extracted.strip()) > 200:
            return re.sub(r"\s+", " ", extracted)[:MAX_TOOL_OUTPUT_CHARS]
    except Exception:
        pass

    # Strategy 2: readability.
    try:
        text = _extract_text(Document(html).summary())
        if len(text.strip()) > 200:
            return text[:MAX_TOOL_OUTPUT_CHARS]
    except Exception:
        pass

    # Strategy 3: whole page, stripped.
    try:
        cleaned = _extract_text(html)
        if cleaned:
            return cleaned[:MAX_TOOL_OUTPUT_CHARS]
    except Exception as exc:
        return f"Failed to extract content from the page: {exc}"

    return "Could not extract meaningful content from the page."


# Only these AST nodes may appear in an expression. Anything else -- a name, a
# call, an attribute, a subscript -- is rejected before evaluation, so a model
# cannot reach __import__, open, or any attribute of any object.
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

MAX_EXPONENT = 100


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric literals are allowed")
        return node.value

    if isinstance(node, ast.BinOp):
        op = _ALLOWED_OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        left, right = _eval_node(node.left), _eval_node(node.right)
        # 9**9**9 would hang the process, so cap the exponent.
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent too large (max {MAX_EXPONENT})")
        return op(left, right)

    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"operator not allowed: {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    raise ValueError(f"expression element not allowed: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression.

    Examples:
    - 10 + 5
    - 25 * 4
    - 100 / 5
    - (10 + 5) * 2
    """

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval_node(tree.body))
    except ZeroDivisionError:
        return "Division by zero"
    except Exception as exc:
        return f"Invalid mathematical expression: {exc}"


TOOL_REGISTRY = {
    "web_search": web_search,
    "scrape_url": scrape_url,
    "calculator": calculator,
}
