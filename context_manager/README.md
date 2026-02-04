# 🧠 LLM Context Manager — Long Conversation Handling System

A clean, **production-style context management pipeline** built to demonstrate real LLM engineering skills: token accounting,
rolling context compression, summarization, and memory-efficient dialogue handling.

This project shows how to **engineer memory around stateless LLMs** so they can handle long, multi-turn conversations 
without exceeding context limits or losing critical information.

---

## 🚀 Key Features

### ✅ Automatic Context Window Management

 - Tracks token usage with **tiktoken**
 - Detects when conversation length exceeds model limits
 - Prevents hard truncation that causes memory loss

### ✅ Rolling Context Compression

 - Older dialogue turns are compressed instead of deleted
 - Maintains recent turns in full detail
 - Simulates real-world assistant memory behavior

### ✅ Local Summarization Pipeline

 - Uses a **lightweight summarization model** for memory efficiency
 - Converts long conversation history into compact semantic summaries
 - Preserves important facts while reducing token footprint

### ✅ Transparent Debugging

 - Outputs structured context snapshots to JSON
 - Allows inspection of:
    - What was summarized
    - What was kept
    - Token lengths per segment

---

## 🏗 Production-Style Architecture

```
 ├── data/
 │   └── long_dialogue.txt        # Test conversation
 │
 ├── src/
 │   ├── run_pipeline.py          # Main pipeline entrypoint
 │   ├── context_builder.py       # Context memory controller
 │   ├── summarizer.py            # Dialogue summarization
 │   ├── compressor.py            # Context compression strategy
 │   ├── tokenizer_utils.py       # Token counting (tiktoken)
 │   ├── visualizer.py            # Debug output generator
 │   └── utils.py
 │
 ├── configs/
 │   └── context_config.yaml      # Token limits & model settings
 │
 ├── outputs/
 │   └── context_debug.json       # Context inspection file
 │
 ├── requirements.txt
 └── README.md
```

---

## 🔧 Installation

```bash
git clone https://EugeneMurzo@bitbucket.org/EugeneMurzo/llm_practice.git
cd context_manager
pip install -r requirements.txt
```

### ⚠️ Hardware Notes

 - Summarization can run on **CPU or GPU**
 - Designed to work even on **limited VRAM systems** using small models

---

## ▶️ Running the Pipeline

```bash
python -m src.run_pipeline
```

The system will:

1. Load a long multi-turn conversation
2. Build context incrementally
3. Track token usage
4. Trigger summarization when limits are exceeded
5. Produce a compressed final context

Debug output is saved to:

```
outputs/context_debug.json
```

---

## 📈 How It Works

### 1️⃣ Context Building (`context_builder.py`)

Acts as the **memory controller**:

 - Stores conversation turns
 - Tracks total token count
 - Decides when compression is required

### 2️⃣ Token Accounting (`tokenizer_utils.py`)

Uses **tiktoken** for accurate token estimation.

Why it matters:

> Production systems must know token usage precisely to avoid failures and control cost.

### 3️⃣ Compression Strategy (`compressor.py`)

Implements **rolling memory logic**:

 - Oldest turns → selected for summarization
 - Newest turns → preserved for short-term context

This mimics **how advanced AI assistants retain long-term memory**.

### 4️⃣ Summarization (`summarizer.py`)

 - Uses a **small HF summarization model**
 - Converts long dialogue into a short memory block
 - Designed for low GPU memory consumption

This acts as **long-term compressed memory**.

### 5️⃣ Context Visualization (`visualizer.py`)

Creates structured debug output:

```
[
  {"turn_id": 3,
   "content": "Assistant: Metrics like ROUGE, BERTScore, or semantic similarity with the original text can be used.",
   "length": 15}
]
```

Makes context evolution **observable and testable**.

---

## 🧪 What This Project Simulates

| Real LLM Production Problem | Implemented Solution    |
| --------------------------- | ----------------------- |
| Context window overflow     | Token tracking + limits |
| Forgetting early facts      | Dialogue summarization  |
| Rising inference costs      | Context compression     |
| Long user chats             | Rolling memory system   |
| Debugging memory behavior   | Context visualization   |

---

## 🛠 Tech Stack

 - **Python**
 - **Hugging Face Transformers**
 - **Small summarization model**
 - **tiktoken** for token counting
 - **YAML config system**
 - **LLMLingua** for advanced compression

---

## 🧩 Future Work / Extensions

 - 🔍 Replace summaries with **vector database retrieval (RAG memory)**
 - 📊 Automatic summary quality evaluation (ROUGE, BERTScore)
 - 🧠 Entity & fact extraction instead of free-form summarization
 - 🔁 Adaptive compression based on token pressure
 - 🌍 Multilingual dialogue handling

---

## 📌 Why This Project Demonstrates Engineering Strength

This repository proves the ability to:

 - Design systems for LLM memory management
 - Handle token budgeting and context limits
 - Build scalable dialogue pipelines
 - Implement realistic assistant memory behavior
 - Debug and visualize internal LLM context state

---

## ✅ Summary

**LLM Context Manager** is a mini production-style memory system for large language models:

 - Long conversation handling
 - Token-aware context control
 - Rolling summarization
 - Efficient, inspectable, and extensible

Exactly the kind of infrastructure modern LLM products rely on — and the kind of engineering skill companies look for
in LLM/AI engineers.