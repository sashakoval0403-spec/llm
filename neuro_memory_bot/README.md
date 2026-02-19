# 🧠 NeuroMemory Bot

> Memory-driven conversational agent built with **LangGraph, Ollama (Llama3)** and **ChromaDB**.
> 
>Demonstrates short-term + long-term memory architecture using modern LLM tooling.

---

## 🚀 Overview

**NeuroMemory Bot** is a graph-based conversational agent that implements:

 - 🧩 Persistent short-term memory (SQLite via LangGraph Checkpointer)
 - 🧠 Long-term semantic memory (ChromaDB + embeddings)
 - 📝 Fact extraction pipeline (LLM-powered summarization)
 - 🔄 Retrieval-augmented personalization
 - 🏗 Clean modular architecture

This project demonstrates modern best practices for building stateful LLM systems.

---

## 🏛 Architecture

The system is built as a **LangGraph workflow**:

```
START
  ↓
[retrieve] → fetch relevant long-term memories
  ↓
[generate] → produce response using context
  ↓
[process_memory] → extract and store new facts
  ↓
END
```

## Memory Layers

### 1️⃣ Short-Term Memory (Session Memory)

 - Powered by `LangGraph + SqliteSaver`
 - Stored in: `data/state.sqlite`
 - Automatically persists conversation history between runs
 - Scoped by `thread_id`

### 2️⃣ Long-Term Memory (Semantic Memory)

 - Powered by `ChromaDB`
 - Embeddings: `all-MiniLM-L6-v2`
 - Stores **summarized facts**, not raw chat
 - Retrieval via similarity search

---

## 🗂 Project Structure

```
neuro_memory_bot/
├── data/
│   ├── chroma_db/           # Long-term memory (vector DB)
│   └── state.sqlite         # Short-term memory (session history)
├── src/
│   ├── config.py            # Model & path configuration
│   ├── vector_store.py      # Long-term memory layer
│   ├── summarizer.py        # Fact extraction logic
│   ├── state.py             # Typed LangGraph state
│   └── graph.py             # Graph definition (nodes & edges)
├── main.py                  # CLI entry point
└── requirements.txt
```

---

## 🧠 How Memory Works

### Step 1 — User Message
User sends a message via CLI.

### Step 2 — Retrieval
The last user message is used to query ChromaDB:

```
long_term_mem.search(last_message)
```

Relevant past facts are injected into the system prompt.

### Step 3 — Response Generation

The LLM receives:

 - Full short-term conversation history
 - Retrieved long-term facts
 - System instructions

This enables **context-aware personalization**.

### Step 4 — Memory Processing
After generation:

 - The latest interaction is analyzed.
 - The LLM extracts a concise fact.
 - If meaningful → stored in vector database.

Example stored memory:

```
User prefers Python for backend development.
```

Not raw chat. Just distilled knowledge.

---

## ⚙️ Tech Stack

 - 🧠 LLM: Ollama (Llama3)
 - 📚 Orchestration: LangGraph
 - 🔄 Memory Persistence: SQLite Checkpointer
 - 🔍 Vector DB: Chroma
 - 🧬 Embeddings: HuggingFace (all-MiniLM-L6-v2)

---

## 🛠 Installation

### 1️⃣ Install Ollama via official installer

Pull model:

```bash
ollama pull llama3
```

### 2️⃣ Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Bot

```bash
python main.py
```

---
## 🧪 Example Interaction

```
You: my name is John
Bot: Nice to meet you, John! Since we don't have any prior conversations or memories to draw from, let's start fresh. How can I assist you today?

💾 [Memory]: Saved new fact -> 'The user's name is John.'
You: What's my name?
Bot: Your name is John!

💾 [Memory]: Saved new fact -> 'The user has been previously identified as "John".'
You:
```

---
## 🔥 Why This Project Matters

This is not a **simple chatbot**.

It demonstrates:

 - Graph-based LLM orchestration
 - Stateful multi-turn conversations
 - Hybrid memory systems
 - Retrieval-augmented personalization
 - Modular LLM system design

This architecture can be extended to:

 - Multi-user SaaS agents
 - AI companions
 - Knowledge assistants
 - Coaching bots
 - Long-term memory agents

---
## 🧩 Key Engineering Decisions

### ✔ Separate memory layers
Short-term and long-term memory are isolated.

### ✔ Store summaries, not noise
Reduces token waste and improves retrieval quality.

### ✔ Persistent sessions
Conversation history survives restarts.

### ✔ Graph-based execution
Avoids brittle chain-based logic.

---
## 🚀 Possible Extensions

 - Memory scoring & decay
 - MMR retrieval
 - Memory importance classification
 - Multi-agent setup
 - Web interface (FastAPI + WebSocket)
 - User-based memory isolation
 - Tool integration

---
### 🧠 Learning Goals Demonstrated

This project showcases understanding of:

 -  LLM context management
 -  Memory compression strategies
 -  RAG systems
 -  Vector databases
 -  Graph-based LLM workflows
 -  Production-oriented design patterns

---
### 🎯 Summary

NeuroMemory Bot is a modern, architecture-driven conversational system
with persistent multi-layer memory built using LangGraph.

A foundation for real AI systems.Built as a portfolio project to demonstrate modern LLM system engineering.