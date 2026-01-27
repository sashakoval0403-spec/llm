# Hybrid Retrieval Service

**Production-style hybrid search system combining BM25 keyword retrieval and semantic vector search**

This project demonstrates how to build a **real-world hybrid retrieval system** that merges **lexical search (BM25)** and **semantic search (embeddings + FAISS)** into a unified, configurable pipeline.

It is designed to show that the engineer understands:

 -  The **difference between keyword and semantic retrieval**
 - Why **hybrid search outperforms single-method retrieval**
 - How to build **modular, production-ready indexing pipelines**
 - How to keep **embeddings stored efficiently (not in JSON blobs)**

---

## 🎯 Project Goal

Modern RAG and search systems rarely rely on a single retrieval strategy.
This project implements a **hybrid retriever** that supports:

| Mode              | Description                                                               | Use Case                                         |
| ----------------- | ------------------------------------------------------------------------- | ------------------------------------------------ |
| **BM25**          | Keyword-based retrieval using term frequency & inverse document frequency | Exact matches, terminology, legal/technical text |
| **Semantic**      | Dense vector similarity search using embeddings + FAISS                   | Paraphrased queries, conceptual similarity       |
| **Hybrid Fusion** | Weighted combination of both signals                                      | Production RAG, enterprise search                |


---

## 🧠 Why Hybrid Retrieval Matters

| Problem             | Pure BM25 | Pure Embeddings | Hybrid |
| ------------------- | --------- | --------------- | ------ |
| Exact keyword match | ✅ Strong  | ❌ Weak          | ✅      |
| Paraphrased meaning | ❌ Weak    | ✅ Strong        | ✅      |
| Rare terminology    | ✅         | ❌               | ✅      |
| Noisy queries       | ❌         | ✅               | ✅      |

Hybrid search gives **robustness + semantic understanding**, which is exactly what real-world systems need.

---

## 📁 Project Structure

```
hybrid_retrieval_service/
├── data/
│   └── documents/              # Raw .txt documents to index
│
├── indexes/
│   ├── bm25/                   # Whoosh BM25 index
│   └── faiss/                  # FAISS vector index + text mapping
│
├── src/
│   ├── ingest.py               # Builds both BM25 and FAISS indexes
│   ├── bm25_retriever.py       # Keyword retrieval
│   ├── semantic_retriever.py   # Embedding-based retrieval
│   ├── hybrid_retriever.py     # Fusion logic
│   ├── embeddings.py           # Embedding model wrapper
│   ├── utils.py                # Config + helpers
│   └── api.py                  # Interactive retrieval interface
│
├── configs/
│   └── retrieval_config.yaml
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```
git clone https://EugeneMurzo@bitbucket.org/EugeneMurzo/llm_practice.git
cd hybrid_retrieval_service
pip install -r requirements.txt
```

## **Requirements**

 - Python 3.10+
 - Works on CPU (FAISS CPU version used)
 - No paid APIs required

---

## 📄 Preparing Documents

Place `.txt` files into:

```
data/documents/
```

These files will be:
1. Split into overlapping chunks
2. Indexed in BM25
3. Embedded and stored in a FAISS vector index

---

## 🏗 Building the Indexes

```
python -m src.ingest
```

This step:

 - Splits documents into chunks
 - Builds **BM25 Whoosh index**
 - Computes embeddings using Sentence Transformers
 - Builds **FAISS vector index**
 - Stores text separately from vectors (production best practice)

Output directories:

```
indexes/bm25/
indexes/faiss/
```

---

## 🔎 Running Retrieval

Start the interactive retrieval interface:

```
python -m src.api
```

Then enter queries like:

```
Enter query: Why is chunk size important when building a retrieval-augmented generation system?
```

You will see ranked results with their source:
```
[hybrid] 0.271 → mall, important context may be lost. If they are too large, retrieval becomes less precise
and the model’s context windo...
[hybrid] 0.270 →at once. If too many documents are retrieved, important information may be truncated. Techniques such as reranking...
```

---

## ⚙️ Configuration

`configs/retrieval_config.yaml`

```
top_k: 5

hybrid:
  mode: "fusion"   # "bm25" | "semantic" | "fusion"
  alpha: 0.5       # weight for semantic score in fusion
```

You can instantly switch between:
 - Pure keyword search
 - Pure vector search
 - Weighted hybrid fusion

---

## 🧩 Technical Design Highlights

### 📌 Separate Indexes (Production Practice)

Embeddings are stored in **FAISS**, not inside JSON or a database text field.
Text chunks are stored separately and mapped via index IDs.

### 📌 Score Fusion

Hybrid retrieval uses a **weighted linear combination**:

```
final_score = (1 - alpha) * bm25_score + alpha * semantic_score
```

This mirrors how many production search systems combine multiple ranking signals.

### 📌 Modular Retrieval Layer

Each retriever is isolated:

 - `BM25Retriever`
 - `SemanticRetriever`
 - `HybridRetriever`

This makes it easy to:

 - Add rerankers
 - Add filters
 - Plug into a RAG pipeline

---

### 📈 How This Scales to Production

This architecture can be extended into:
 - A FastAPI retrieval microservice
 - A RAG backend for LLM applications
 - A search layer for enterprise document systems

You could replace:

 - Whoosh → Elasticsearch
 - FAISS → Milvus / Pinecone

without changing the overall system design.

---

### 🧠 Skills Demonstrated

This project proves practical understanding of:

 - ✅ Information Retrieval fundamentals (BM25 vs dense search)
 - ✅ Vector search with FAISS
 - ✅ Embedding pipelines
 - ✅ Indexing pipelines and chunking strategies
 - ✅ Hybrid ranking and score fusion
 - ✅ Modular, configurable system design

This is **the kind of retrieval infrastructure used inside real RAG systems.**

---

### Possible Extensions

 - Cross-encoder reranking
 - Metadata filtering
 - REST API service
 - Retrieval evaluation metrics (Recall@K, MRR)
 - Query expansion
 - Multi-lingual embeddings

---

### ✅ Summary

**Hybrid Retrieval Service** is a production-style implementation of a modern search stack:

 - Keyword search for precision
 - Semantic search for meaning
 - Hybrid fusion for robustness

It demonstrates the ability to design **scalable, modular retrieval systems** — a core skill for LLM, RAG, and search engineering roles.