import sqlite3
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage

from src.state import AgentState
from src.config import LLM_MODEL_NAME, SQLITE_PATH
from src.vector_store import LongTermMemory
from src.summarizer import Summarizer

# --- Component initialization ---
llm = ChatOllama(model=LLM_MODEL_NAME, temperature=0.7)
long_term_mem = LongTermMemory()
summarizer = Summarizer()


# --- Graph Nodes ---

def retrieve_node(state: AgentState):
    """Step 1: Search for information in long-term memory based on the user's last message"""
    last_message = state["messages"][-1].content
    context = long_term_mem.search(last_message)
    return {"retrieved_context": context}


def generate_node(state: AgentState):
    """Step 2: Generate a response using the conversation history (in messages) and retrieved context"""
    context = state["retrieved_context"]

    system_msg = (
        "You are a helpful assistant. "
        "Use the following retrieved memories from past conversations to personalize your answer.\n"
        f"--- LONG-TERM MEMORY ---\n{context}\n------------------------"
    )

    # LangGraph automatically pulls message history from state["messages"]
    # We prepend the SystemMessage at the beginning
    messages = [SystemMessage(content=system_msg)] + state["messages"]

    response = llm.invoke(messages)
    return {"messages": [response]}


def summarize_and_store_node(state: AgentState):
    """Step 3: (Background) Analyze the latest exchange and store the key insight in the vector store"""
    messages = state["messages"]
    if len(messages) >= 2:
        last_human = messages[-2].content
        last_ai = messages[-1].content

        # Generate a "fact"
        fact = summarizer.summarize_interaction(last_human, last_ai)

        if "skip" not in fact.lower():
            long_term_mem.add_memory(fact)
            print(f"\n💾 [Memory]: Saved new fact -> '{fact}'")

    return {}


# --- Graph assembly ---

def build_graph():
    # Configure persistence (short-term memory stored on disk)
    # This is analogous to RunnableWithMessageHistory, but at the graph architecture level
    conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
    memory_saver = SqliteSaver(conn)

    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("process_memory", summarize_and_store_node)

    # Build execution flow
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", "process_memory")
    workflow.add_edge("process_memory", END)

    return workflow.compile(checkpointer=memory_saver)