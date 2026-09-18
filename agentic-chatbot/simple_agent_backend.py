from typing import TypedDict, Annotated, Literal
import operator
from langchain_groq import ChatGroq
import os
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver, SqliteSaver
from dotenv import load_dotenv

load_dotenv()


llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=os.environ.get("CHAT_GROQ_KEY"),
    reasoning_effort='none'
)

class ChatState(TypedDict):

    messages : Annotated[list[BaseMessage], add_messages]


def chat_node(state : ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {
        'messages' : [response]
    }

checkpoint = MemorySaver()
graph = StateGraph(ChatState)

graph.add_node('chat_node', chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

workflow = graph.compile(checkpointer=checkpoint)

"""thread_id = '1'

while True:
    user_message = input("Please Type in your message here  : ")

    print('user' , user_message)
    if user_message.strip().lower() in ['exit', 'quit', 'bye']:
        break
    config = {'configurable' : {'thread_id' : thread_id}}
    result = workflow.invoke(
        {'messages' : [HumanMessage(content=user_message)]}, config=config)
    print('AI Message', result['messages'][-1].content)"""