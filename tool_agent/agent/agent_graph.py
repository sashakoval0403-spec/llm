import re
from langgraph.graph import StateGraph, END
from agent.llm_wrapper import generate
from tools.calculator_tool import calculator
from tools.wiki_tool import search_wikipedia


tools = {
    "calculator": calculator,
    "search_wikipedia": search_wikipedia
}

def detect_tool(user_input: str):
    if re.search(r"\d", user_input) and any(op in user_input for op in "+-*/"):
        return "calculator"
    factual_words = ["who", "when", "where", "born", "died", "capital"]
    if any(w in user_input.lower() for w in factual_words):
        return "search_wikipedia"
    return None

def router_node(state):
    user_input = state["input"]
    history = state.get("history", "")
    tool = detect_tool(user_input)
    if tool:
        return {"route": "tool", "tool_name": tool, "input": user_input, "history": history}
    else:
        return {"route": "llm", "input": user_input, "history": history}

def tool_node(state):
    tool_name = state["tool_name"]
    user_input = state["input"]
    history = state.get("history", "")
    print(f"[TOOL USED] {tool_name} | INPUT: {user_input}")

    if tool_name in tools:
        result = tools[tool_name](user_input)
    else:
        result = f"Tool '{tool_name}' not implemented."
    return {"tool_result": result, "input": user_input, "history": history}

def sanitize_llm_output(text: str) -> str:
    if "Assistant:" in text:
        text = text.split("Assistant:", 1)[-1]

    forbidden_markers = [
        "You are an AI assistant",
        "You will be given a task",
        "Context:",
        "Conversation:",
        "User:",
    ]

    for marker in forbidden_markers:
        if marker in text:
            text = text.split(marker)[0]

    return text.strip()


def llm_node(state):
    history = state.get("history", "")
    user_input = state["input"]

    # ---------- PROMPT ----------
    if "tool_result" in state:
        prompt = f"""You are a helpful AI assistant.

User question: {user_input}
Tool result: {state['tool_result']}

Give a clear and natural answer to the user based on the tool result.
Assistant:"""
    else:
        prompt = f"""You are a helpful AI assistant in a conversation.

Previous dialogue:
{history}
User: {user_input}
Assistant:"""

    # ---------- GENERATION ----------
    raw_answer = generate(prompt)

    # ---------- CLEAN MODEL GARBAGE ----------
    answer = sanitize_llm_output(raw_answer)

    # ---------- SAVE CLEAN HISTORY ONLY ----------
    new_history = history + f"\nUser: {user_input}\nAssistant: {answer}\n"

    return {
        "final_answer": answer,
        "history": new_history,
        "input": user_input
    }




graph = StateGraph(dict)
graph.add_node("router", router_node)
graph.add_node("tool", tool_node)
graph.add_node("llm", llm_node)

graph.set_entry_point("router")

graph.add_conditional_edges(
    "router",
    lambda state: state["route"],
    {"tool": "tool", "llm": "llm"}
)

graph.add_edge("tool", "llm")
graph.add_edge("llm", END)

agent_executor = graph.compile()
