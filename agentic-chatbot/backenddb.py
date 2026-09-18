import os
import sqlite3
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()


search = TavilySearch(max_results = 5, topic = 'general', search_depth = 'advanced')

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
        result = eval(expression)
        return str(result)
    except Exception:
        return "Invalid mathematical expression"

tools = [search, calculator]

llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=os.environ.get("CHAT_GROQ_KEY"),
    reasoning_effort='none'
)

llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):

    messages : Annotated[list[BaseMessage], add_messages]


def chat_node(state : ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {
        'messages' : [response]
    }

tool_node = ToolNode(tools)

conn = sqlite3.connect(database='Chat-bot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn)
graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

workflow = graph.compile(checkpointer=checkpointer)

def get_all_threads():
    all_threads = set()

    for checkpoint_tuple in checkpointer.list(None):
        thread_id = checkpoint_tuple.config['configurable']['thread_id']
        all_threads.add(thread_id)

    return list(all_threads)