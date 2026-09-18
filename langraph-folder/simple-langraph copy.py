from typing import TypedDict
from langchain_groq import ChatGroq
import os
from langgraph.graph import StateGraph, START, END, MessagesState
from dotenv import load_dotenv

load_dotenv()


class State(TypedDict):
    question : str
    answer : str


llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=os.environ.get("CHAT_GROQ_KEY")
)


def llm_chat(state : State):
    question = state["question"]
    response = llm.invoke(question)
    return {
        "answer" : response.content.split("</think>")[-1].strip()
    }

graph = StateGraph(State)
graph.add_node('llm_chat', llm_chat)
graph.add_edge(START, 'llm_chat')
graph.add_edge('llm_chat', END)
workflow = graph.compile()
final_state = workflow.invoke({'question' : "what is 50 degree cel in farhenit"})

print(final_state)



# Define State
"""class TemperatureState(TypedDict):
    temp_cel : float
    temp_f : float
    weather_label : float


#define and compile gragh

def convert_temp(state : TemperatureState) -> TemperatureState:
    celsius = state['temp_cel']
    fahernhit  = (celsius * (9/5)) + 32
    return {
        'temp_f' : round(fahernhit, 2)
    }

def label_weather(state: TemperatureState) -> TemperatureState:
    temperature_in_f = state['temp_f']
    if temperature_in_f > 80:
        return {"weather_label": "Hot"}

    elif temperature_in_f > 50:
        return {"weather_label": "Warm"}

    else:
        return {"weather_label": "Cold"}
     



graph = StateGraph(TemperatureState)
# add nodes
graph.add_node('convert_temp', convert_temp)
graph.add_node('label_weather', label_weather)

graph.add_edge(START, 'convert_temp')
graph.add_edge('convert_temp', 'label_weather')
graph.add_edge('label_weather', END)
workflow = graph.compile()

initial_state = {'temp_cel':30}
final_state = workflow.invoke(initial_state)

print(final_state)
"""






