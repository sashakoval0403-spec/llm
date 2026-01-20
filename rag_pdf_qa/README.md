# RAG PDF QA — Production-Ready Retrieval-Augmented Generation (Local LLM)

A **production-oriented Retrieval-Augmented Generation (RAG) pipeline** for question answering over PDFs using **local models only**.

Designed to demonstrate **real-world LLM engineering skills**: document ingestion, chunking, embedding caching, vector search, and controlled generation — without relying on proprietary APIs.

This project shows that I can **design, implement, and reason about RAG systems end-to-end**, with clean structure, reproducibility, and extensibility in mind.

---

## 🎯 Project Goal
Build a **mini QA system that “reads PDFs”** by:
1. Indexing documents into a vector store
2. Retrieving semantically relevant chunks
3. Feeding them into a local LLM for grounded generation

**No OpenAI tokens. No shortcuts. Fully local.**

---

## 🚀 Key Features

### ✅ End-to-End RAG Pipeline

 - PDF → chunks → embeddings → vector store
 - Semantic retrieval
 - Context-aware answer generation

### ✅ Local-Only Stack (API-Free)

 - Hugging Face sentence-transformers for embeddings
 - Chroma as persistent vector store
 - Local LLM wrapper (CPU/GPU compatible)
 - No vendor lock-in

### ✅ Production-Grade Data Flow
 
 - Deterministic chunking (config-driven) 
 - Embedding reuse via persistent storage
 - Explicit metadata (source, page, chunk_id)
 - Clear separation of ingestion, retrieval, and generation

### ✅ Configurable & Reproducible

 - All key parameters live in `configs/rag_config.yaml`
 - Easy to swap:
    - embedding models
    - chunk sizes
    - vectorstore location
    - LLM backend

---

## 📁 Repository Structure

```
rag_pdf_qa/
├── data/
│   └── raw_pdfs/           # Source PDF documents
├── vectorstore/
│   └── chroma/             # Persistent Chroma DB
├── src/
│   ├── ingest.py           # PDF → chunks → embeddings
│   ├── retriever.py        # Semantic search over vectorstore
│   └── rag_pipeline.py     # Retrieval + prompt + generation
├── generation/
│   ├── llm.py              # Local LLM wrapper
│   └── utils.py            # Config loading, helpers
├── configs/
│   └── rag_config.yaml     # Central configuration
├── requirements.txt
└── README.md

```

---

## 🧠 How It Works

### 1️⃣ Ingestion (`ingest.py`)

 - Loads PDFs from `data/raw_pdfs/`
 - Splits text into **overlapping chunks**
 - Generates embeddings using a local sentence-transformer
 - Stores chunks + metadata in a **persistent Chroma vectorstore**

```PDF → Pages → Chunks → Embeddings → Vector DB```

Embeddings are computed **once** and reused.

---

### 2️⃣ Retrieval (`retriever.py`)

 - Converts user query → embedding
 - Performs semantic similarity search
 - Returns top-k most relevant chunks
 - Preserves metadata for traceability

This is the **core grounding mechanism** of the system.

---

### 3️⃣ Generation (`rag_pipeline.py`)

 - Assembles prompt:
     - user question
     - retrieved context
     - system instructions
 - Feeds prompt into a **local LLM**
 - Produces an answer grounded in retrieved documents

No hallucination-friendly “raw generation”.

---

### 4️⃣ Local LLM Wrapper (`llm.py`)

 - Abstracts away model loading & generation
 - Can be backed by:
     - Hugging Face causal LMs
     - quantized models
     - CPU or GPU inference
 - Clean interface → easy to swap models

---

## ▶️ Usage

1. **Install dependencies**

```
pip install -r requirements.txt
```

2. **Put PDFs into:**

```
data/raw_pdfs/
```

3. **Build the vector store**

```
python -m src.ingest
```

4. **Run RAG pipeline**

```
python -m src.rag_pipeline
```

---

## 🧰 Tech Stack

 - **Embeddings:** `sentence-transformers`
 - **Vector Store:** `Chroma`
 - **Text Splitting:** `langchain-text-splitters`
 - **LLM:** `Local Hugging Face models`
 - **Config:** `YAML`
 - **Language:** `Python 3.10+`

---

## ⚡ Best Practices Applied

 - Chunk size tuned for retrieval quality
 - Chunk overlap to preserve semantic continuity
 - Embedding caching via persistent vectorstore
 - Explicit metadata for debugging & evaluation
 - No hidden global state
 - Minimal but extensible abstractions

---

## 📈 Possible Extensions

 - Evaluation metrics (retrieval recall, answer faithfulness)
 - Hybrid search (BM25 + embeddings)
 - Streaming generation
 - Multi-PDF routing
 - UI (CLI / Streamlit)
 - Quantized inference (GGUF / GPTQ)

---

## 🧑‍💻 Why This Matters for Employers

This project demonstrates that I can:

 - Design a real RAG architecture, not just call APIs
 - Understand retrieval vs generation failure modes
 - Write clean, maintainable ML code
 - Think in terms of scalability and reproducibility
 - Work under real constraints (no paid APIs)

---

## ✅ Summary

RAG PDF QA is a clean, production-ready mini-system that shows:
 - End-to-end RAG understanding
 - Local LLM competence
 - Strong engineering structure
 - Practical ML/LLM decision-making