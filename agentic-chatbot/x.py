from backenddb import workflow, get_all_threads

from langchain_core.messages import HumanMessage, AIMessage

import streamlit as st
import uuid


# ============================================================
# Thread Functions
# ============================================================

def generate_thread_id():
    """Generate a unique ID for a conversation."""
    return str(uuid.uuid4())


def add_thread(thread_id):
    """Add a thread to the sidebar if it is not already there."""
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    """Create a new conversation."""

    # Generate a new conversation ID
    new_thread_id = generate_thread_id()

    # Make it the current conversation
    st.session_state["thread_id"] = new_thread_id

    # New conversation starts with no messages
    st.session_state["message_history"] = []

    # Add the new conversation to sidebar
    add_thread(new_thread_id)


def load_conversation(thread_id):
    """Load messages belonging to a specific conversation."""

    state = workflow.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    # Get messages from LangGraph state
    return state.values.get("messages", [])


# ============================================================
# Streamlit Page
# ============================================================

st.title("Agentic Chatbot with LangGraph")


# ============================================================
# Initialize Session State
# ============================================================

# Current conversation messages
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


# Current conversation ID
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()


# All conversation IDs
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()


# Make sure current thread appears in sidebar
add_thread(st.session_state["thread_id"])


# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("My Conversations")


# ------------------------------------------------------------
# New Chat Button
# ------------------------------------------------------------

if st.sidebar.button("New Chat"):

    reset_chat()

    # Refresh the UI
    st.rerun()


# ------------------------------------------------------------
# Existing Conversations
# ------------------------------------------------------------

for thread_id in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(
        thread_id,
        key=f"thread_{thread_id}"
    ):

        # Make selected thread the current thread
        st.session_state["thread_id"] = thread_id

        # Load conversation from SQLite/LangGraph
        messages = load_conversation(thread_id)

        # Convert LangChain messages into Streamlit format
        temp_messages = []

        for message in messages:

            if isinstance(message, HumanMessage):

                temp_messages.append({
                    "role": "user",
                    "content": message.content
                })

            elif isinstance(message, AIMessage):

                temp_messages.append({
                    "role": "assistant",
                    "content": message.content
                })

        # Replace current UI history
        st.session_state["message_history"] = temp_messages

        # Refresh UI
        st.rerun()


# ============================================================
# Display Current Conversation
# ============================================================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.write(message["content"])


# ============================================================
# Chat Input
# ============================================================

user_input = st.chat_input("Type here")


if user_input:

    # --------------------------------------------------------
    # Add user's message to UI
    # --------------------------------------------------------

    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)


    # --------------------------------------------------------
    # LangGraph Configuration
    # --------------------------------------------------------

    config = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        }
    }


    # --------------------------------------------------------
    # Get AI Response
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        ai_message = st.write_stream(

            message_chunk.content

            for message_chunk, metadata in workflow.stream(

                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },

                config=config,

                stream_mode="messages"

            )

            if isinstance(message_chunk, AIMessage)
        )


    # --------------------------------------------------------
    # Save AI response to UI history
    # --------------------------------------------------------

    st.session_state["message_history"].append({
        "role": "assistant",
        "content": ai_message
    })