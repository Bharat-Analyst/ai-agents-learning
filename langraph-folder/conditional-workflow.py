from typing import TypedDict, Annotated, Literal
import operator
from langchain_groq import ChatGroq
import os
from langgraph.graph import StateGraph, START, END, MessagesState
from pydantic import BaseModel, Field

class ModerationState(TypedDict):
    post_content: str
    user_reputation: str
    
    formatted_post: str
    content_flag: str
    result: str


def formatted_post(state : ModerationState):
    content = state['post_content']
    formatted = f"User ({state['user_reputation']}) says: {state['post_content']}"
    return {
        'formatted_post' : formatted
    }

def analyse(state : ModerationState):
    content_to_review = state['formatted_post'].lower()

    if 'spam' in content_to_review or 'buy' in content_to_review:
        flag = 'rejected'
    elif state['user_reputation'] == 'new_user':
        flag = 'review'
    else:
        flag = 'approved'
        
    return {'content_flag': flag}

def approve_post(state: ModerationState):
    result = 'Post published successfully to the timeline.'
    return {'result': result}
def flag_for_review(state: ModerationState):
    result = 'Post sent to the human moderation queue.'
    return {'result': result}
def reject_post(state: ModerationState):
    result = 'Post automatically deleted due to policy violation.'
    return {'result': result}


def check_condition(state: ModerationState) -> Literal["approve_post", "flag_for_review", "reject_post"]:
    if state['content_flag'] == 'approved':
        return "approve_post"
    elif state['content_flag'] == 'review':
        return "flag_for_review"
    else:
        return "reject_post"


graph = StateGraph(ModerationState)

# add the nodes
graph.add_node('format_post', formatted_post)
graph.add_node('analyze_content', analyse)
graph.add_node('approve_post', approve_post)
graph.add_node('flag_for_review', flag_for_review)
graph.add_node('reject_post', reject_post)

graph.add_edge(START, 'format_post')
graph.add_edge('format_post', 'analyze_content')

graph.add_conditional_edges('analyze_content', check_condition)

graph.add_edge('approve_post', END)
graph.add_edge('flag_for_review', END)
graph.add_edge('reject_post', END)

workflow = graph.compile()

initial_state = {
    'post_content': "Check out this amazing new product! Buy Now", 
    'user_reputation': "trusted_user"
}

result = workflow.invoke(initial_state)

print(result)

