from typing import TypedDict, Annotated, Literal
import operator
from langchain_groq import ChatGroq
import os
from langgraph.graph import StateGraph, START, END, MessagesState
from pydantic import BaseModel, Field
from rich import print
from rich.console import Console
from rich.panel import Panel
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=os.environ.get("CHAT_GROQ_KEY")
)

class llm_sentiment(BaseModel):
    sentiment : Literal['positive', 'negative'] = Field(description='Sentiment of the review')

class llm_diagonsis(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(description='The category of issue mentioned in the review')
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(description='The emotional tone expressed by the user')
    urgency: Literal["low", "medium", "high"] = Field(description='How urgent or critical the issue appears to be')

class diagonsisGraph(TypedDict):

    review : str
    sentiment: Literal['positive', 'negative']
    diagnosis : dict
    response : str

sentiment_llm_model = llm.with_structured_output(llm_sentiment)
diagonsis_llm_model = llm.with_structured_output(llm_diagonsis)

def sentiment(state : diagonsisGraph):
    prompt = f'For the following review find out the sentiment \n {state["review"]}'
    response = sentiment_llm_model.invoke(prompt)
    return {
        'sentiment' : response.sentiment
    }

def positive_response(state: diagonsisGraph):

    prompt = f"""Write a warm thank-you message in response to this review:
    \n\n\"{state['review']}\"\n
Also, kindly ask the user to leave feedback on our website."""
    
    response = llm.invoke(prompt).content

    return {'response': response}


def run_diagnosis(state: diagonsisGraph):

    prompt = f"""
    Analyze this customer review.

    Review:
    {state['review']}

    You MUST classify the review using these exact choices:

    issue_type: UX, Performance, Bug, Support, or Other
    tone: angry, frustrated, disappointed, or calm
    urgency: low, medium, or high

    Return the classification.
    """

    response = diagonsis_llm_model.invoke(prompt)

    print(response)

    return {
        'diagnosis': response.model_dump()
    }

def negative_response(state: diagonsisGraph):

    diagnosis = state['diagnosis']

    prompt = f"""You are a support assistant.
The user had a '{diagnosis['issue_type']}' issue, sounded '{diagnosis['tone']}', and marked urgency as '{diagnosis['urgency']}'.
Write an empathetic, helpful resolution message.
"""
    response = llm.invoke(prompt).content

    return {'response': response}

def check_sentiment(state: diagonsisGraph) -> Literal["positive_response", "run_diagnosis"]:

    if state['sentiment'] == 'positive':
        return 'positive_response'
    else:
        return 'run_diagnosis'

graph = StateGraph(diagonsisGraph)
graph.add_node('find_sentiment', sentiment)
graph.add_node('positive_response', positive_response)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('negative_response', negative_response)

#add conditional
graph.add_edge(START, 'find_sentiment')
graph.add_conditional_edges('find_sentiment',check_sentiment)
graph.add_edge('positive_response', END)

graph.add_edge('run_diagnosis', 'negative_response')
graph.add_edge('negative_response', END)

workflow = graph.compile()

intial_state={
    'review': "The software has potential, but the performance is inconsistent and the interface can be confusing at times. Frequent bugs and slow customer support made the overall experience frustrating. Needs significant improvement."
}
result = workflow.invoke(intial_state)

from rich.console import Console
from rich.panel import Panel

console = Console()

console.print(
    Panel(
        result["review"],
        title="📝 Review",
        border_style="blue"
    )
)

console.print(
    Panel(
        result["sentiment"],
        title="😊 Sentiment",
        border_style="green"
    )
)

console.print(
    Panel(
        result["response"],
        title="🤖 Response",
        border_style="cyan"
    )
)