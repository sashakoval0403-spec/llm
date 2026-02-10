# 🧠 Tool-Augmented LLM Agent (ReAct Style)

A lightweight **tool-using AI agent** built with **LangGraph** and a local **open-source LLM**.

This project demonstrates how to make an LLM **reason, decide when to use tools, call them, and incorporate results** into
final answers — a core pattern behind modern AI agents.

---

## 🚀 Features

 - ✅ ReAct-style reasoning loop (Think → Tool → Observe → Answer)
 - ✅ Dynamic tool selection based on user intent
 - ✅ Real tool execution (not mock responses)
 - ✅ Conversation memory (basic dialogue history)
 - ✅ Clean modular architecture (easy to extend)

---

##  🏗️ Architecture Overview

The agent is built as a **stateful graph workflow** using **LangGraph**.

```
User Input
    ↓
Router Node (tool decision)
    ↓
Tool Node (if needed) ──► Tool Result
    ↓
LLM Node (final reasoning + response)
    ↓
Final Answer
```

### 🔹 Nodes

| Node          | Responsibility                                                  |
| ------------- | --------------------------------------------------------------- |
| **Router**    | Detects whether a tool is needed                                |
| **Tool Node** | Executes external tools safely                                  |
| **LLM Node**  | Generates natural language responses using conversation history |

This structure mirrors **production AI agents**, where reasoning and acting are separated.

---

##  🧰 Available Tools

### 🔢 Calculator

Handles arithmetic expressions.

**Example:**

```
User: 2*2
[TOOL USED] calculator | INPUT: 2*2
Assistant: The calculation 2*2 equals 4. Based on the provided information, you've got it right! Two multiplied by two
indeed results in four. If you have any more questions or need further assistance, feel free to ask.
```

---

### 🌍 Wikipedia Search

Fetches short factual summaries from Wikipedia.

**Example:**

```
User: Where was Alan Turing born?
[TOOL USED] search_wikipedia | INPUT: Where was Alan Turing born?
Assistant: Alan Turing was born on 23 June 1912 in London, England.
```

---

##  🧠 How Tool Selection Works

Tool usage is determined via lightweight intent detection:

| Pattern                                      | Tool               |
| -------------------------------------------- | ------------------ |
| Contains numbers + math operators            | `calculator`       |
| Factual questions (who/where/when/born/etc.) | `search_wikipedia` |
| Everything else                              | LLM only           |


This mimics **early-stage production agents** before adding heavy classifiers.

---

##  💬 Conversation Memory

The agent maintains a simple running **dialogue history**, allowing it to:

 - Remember user-provided information
 - Maintain conversational context
 - Produce more coherent multi-turn responses

**Example:**

```
User: My name is Tom
Assistant: Hi, Tom!
User: What is my name?
Assistant: Hi, Tom! How can I assist you today?
```

---

##  ⚙️ Model Configuration

All generation parameters are controlled via a **separate config file**, including:

 - model_name
 - device
 - max_new_tokens
 - temperature

This mirrors how real production systems externalize model settings.

---

##  ▶️ How to Run

###  1️⃣ Install dependencies

```
pip install -r requirements.txt
```

###  2️⃣ Run the agent

```
python run_agent.py
```

You will see:

```
Tool-augmented agent ready. Type your message.
```

---

##  🧪 Example Session

```
User: Who is Bill Gates?
[TOOL USED] search_wikipedia | INPUT: Who is Bill Gates?
Assistant: Bill Gates was a prominent American business magnate, entrepreneur, philanthropist, and investor. 
He co-founded Microsoft Corporation in 1975 with Paul Allen, revolutionizing the personal computer software industry. 
Gates has been one of the world's wealthiest people since 2006, due primarily to his investments and holdings within
Microsoft. In addition to his business success, he has also made significant contributions through his foundation, 
focusing on education, healthcare, and other societal issues. His impact extends beyond technology; he is known for 
being an advocate for digital literacy and educational reform.
User: 5*67
[TOOL USED] calculator | INPUT: 5*67
Assistant: The product of 5 and 67 equals 335.
```

---

##  🛡️ Safety & Best Practices

This project includes several real-world agent design principles:

 - Tool calls are explicit and logged
 - LLM is not trusted with math or facts blindly
 - Tool results are separated from model reasoning
 - Conversation history is sanitized before reuse
 - Architecture allows adding tool validation / API limits

---

##  📦 Project Structure

```
tool_agent/
│
├── agent/
│   ├── agent_graph.py      # LangGraph workflow
│   └── llm_wrapper.py      # Local model loading + generation 
│
├── tools/
│   ├── calculator_tool.py
│   └── wiki_tool.py
│
├── run_agent.py            # CLI entry point
├── config.py           # Model + sampling configuration
├── README.MD
└── requirements.txt
```

---

##  🔮 Future Improvements

Planned enhancements toward **production-level agents**:

 - Structured tool calling (JSON instead of regex)
 - Better intent classification (small routing model)
 - Memory persistence (vector store / Redis)
 - Tool timeout & error handling
 - Streaming responses
 - Evaluation harness for tool accuracy

---

##  🎯 What This Project Demonstrates

🎯 What This Project Demonstrates

 - LLM orchestration
 - Tool-augmented reasoning
 - Agent control flow
 - Prompt hygiene & output sanitization
 - Separation of reasoning vs acting
 - Building AI systems without paid APIs
