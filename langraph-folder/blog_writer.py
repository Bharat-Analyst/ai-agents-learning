from typing import TypedDict
from langchain_groq import ChatGroq
import os
from langgraph.graph import StateGraph, START, END, MessagesState
from dotenv import load_dotenv

load_dotenv()


class BlogState(TypedDict):
    title : str
    outline : str
    blog : str


llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=os.environ.get("CHAT_GROQ_KEY")
)


def create_outline(state : BlogState):
    title = state["title"]
    prompt = f"""
                Generate a detailed outline for a blog on the topic: {title}

                IMPORTANT:
                Return ONLY the outline.
                Do not include your reasoning.
                Do not include <think> tags.
                """

    outline = llm.invoke(prompt)
    return {
        "outline" :  outline.content
    }

def create_blog(state: BlogState):
    title = state["title"]
    outline = state["outline"]
    prompt = f"""
            Generate the blog on {title} using this outline:

            {outline}

            IMPORTANT:
            Return ONLY the final blog.
            Do not include your reasoning.
            Do not include <think> tags.
            """
    blog = llm.invoke(prompt)
    return {
        "blog" : blog.content
    }

graph = StateGraph(BlogState)

graph.add_node('create_outline', create_outline)
graph.add_node('create_blog', create_blog)


graph.add_edge(START, 'create_outline')
graph.add_edge('create_outline', 'create_blog')
graph.add_edge('create_blog', END)


workflow = graph.compile()

final_state = workflow.invoke({'title' : "Tell me about New AI trends in 2026"})

print(final_state['blog'])