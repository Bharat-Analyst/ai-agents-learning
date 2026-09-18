from typing import TypedDict, Annotated, Literal
import operator
from langchain_groq import ChatGroq
import os
from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="qwen/qwen3.6-27b",
    api_key=os.environ.get("CHAT_GROQ_KEY"),
    reasoning_format='hidden'
)

class post_evaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(..., description="Final evaluation result.")
    feedback: str = Field(..., description="feedback for the Facebook post.")
    
class PostState(TypedDict):
    topic : str
    post : str
    evaluation : Literal["approved", "needs_improvement"]
    feedback : str
    iteration : int
    max_iteration : int

    post_history : Annotated[list[str], operator.add]
    feedback_history : Annotated[list[str], operator.add]

    

structured_evaluation_llm = llm.with_structured_output(post_evaluation, method='json_schema')


def generate(state : PostState):
    prompt = f'Generate a Post for Facebook on this particular Topic : {state["topic"]}'
    post = llm.invoke(prompt)
    return {
        'post' : post.content,
        'post_history' : [post.content]

    }


def evaluation(state : PostState):
    prompt = f'Evaluate the Post based on deceny clarity and orginality POST = {state["post"]}'
    evaluation = structured_evaluation_llm.invoke(prompt)
    return{
        'evaluation' : evaluation.evaluation,
        'feedback' : evaluation.feedback,
        'feedback_history' : [evaluation.feedback]

    }

def optimize_post (state: PostState):
    prompt = f"Optimize the {state['post']} based on the evaluation {state['evaluation']} and feedback {state['feedback']}"
    response = llm.invoke(prompt)
    iteration = state['iteration'] + 1
    return {'post': response.content, 'iteration': iteration, 'post_history': [response.content]}

def route_evaluation(state: PostState):

    if state['evaluation'] == 'approved' or state['iteration'] >= state['max_iteration']:
        return 'approved'
    else:
        return 'needs_improvement'
    
graph = StateGraph(PostState)
graph.add_node('generate', generate)
graph.add_node('evaluate', evaluation)
graph.add_node('optimize', optimize_post)

#Conditional edge
graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')
graph.add_conditional_edges('evaluate',route_evaluation,{'approved': END, 'needs_improvement': 'optimize'})
graph.add_edge('optimize', 'evaluate')

workflow = graph.compile()
result = workflow.invoke({
    'topic': 'agentic AI',
    'iteration': 0,
    'max_iteration': 5
})

print(result)