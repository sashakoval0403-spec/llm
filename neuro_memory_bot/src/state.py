from typing import Annotated, TypedDict, List
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    # add_messages: automatically merges previous history with new messages
    messages: Annotated[List[BaseMessage], add_messages]

    # retrieved_context: this is where we store facts retrieved from long-term memory
    retrieved_context: str