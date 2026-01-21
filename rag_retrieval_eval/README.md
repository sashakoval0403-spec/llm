# RAG Retrieval Evaluation

**Production-oriented evaluation pipeline for Retrieval-Augmented Generation systems**

This repository implements a **standalone, generation-free evaluation framework** for the *retrieval component* of RAG systems.

The project focuses on **measuring retrieval quality independently from LLM generation**, following best practices used in production RAG systems.

> **Key idea:**
> 
> Retrieval is a first-class ML component and must be evaluated *before* involving a language model.

---

## 🎯 Project Goal

 - Evaluate **retrieval effectiveness** in RAG systems
 - Measure **relevance, coverage**, and **faithfulness** of retrieved context
 - Provide **deterministic, reproducible metrics** without relying on LLM generation
 - Enable **error analysis** and iterative retriever improvement


---

## 🧠 Why This Matters

In production RAG systems:

 - Poor retrieval cannot be fixed by a better prompt
 - Generation metrics (BLEU, ROUGE) hide retrieval failures
 - Debugging must start **before the LLM**

This repository evaluates retrieval **as an independent subsystem**, exactly how strong ML/LLM teams work in practice.

---

## 🧩 Core Concepts

### Retrieval-First Evaluation

The pipeline answers the question:

> “*Does the retriever bring the right information for this question?*”

Instead of evaluating generated text, we evaluate:

 - **What was retrieved**
 - **Why it was retrieved**
 - **Whether it contains the necessary information**

---

## 📁 Project Structure

```
rag_retrieval_eval/
├── data/
│   ├── questions.jsonl        # Questions + ground truth concepts
│   └── documents/             # Source documents
│
├── vectorstore/
│   └── chroma/                # Persistent vector index
│
├── src/
│   ├── ingest.py              # Documents → chunks → embeddings
│   ├── retriever.py           # Semantic retrieval layer
│   ├── evaluator.py           # Metric computation orchestration
│   ├── metrics.py             # Custom retrieval metrics
│   ├── pipeline.py            # End-to-end evaluation runner
│   └── utils.py               # Configs, IO, helpers
│
├── configs/
│   └── eval_config.yaml
│
├── outputs/
│   └── reports/
│       └── retrieval_report.json
│
├── requirements.txt
└── README.md

```

Each module has **a single responsibility**, making the system easy to debug, extend, and maintain.

---

## 📊 Evaluation Metrics (No Generation)

This project deliberately **does not use text generation**.

### Implemented Metrics

 - #### Recall@K

Measures whether relevant information appears in the top-K retrieved chunks.

> *Can the retriever find what it is supposed to find?*

 - #### Relevance Score

Estimates semantic alignment between the question and retrieved chunks using embedding similarity.

> *Are the retrieved chunks actually about the question?*

 - #### Faithfulness (Context Coverage)

Checks whether retrieved context contains the required ground-truth concepts.

> *Is it even possible to answer the question using the retrieved information?*

These metrics are **deterministic, interpretable, and debuggable.**

---

## 🧪 Dataset Format

### Questions (`questions.jsonl`)

```
{"question":"What is a Large Language Model?",
"ground_truth":["neural network","next token prediction","pretraining","fine-tuning"]}
```

### Documents

Raw text documents are chunked into **300–500 token segments**, following best practices for retrieval quality.

---

## ▶️ How to Run

### 1️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Index documents

```
python -m src.ingest
```

This step:

 - Loads documents
 - Splits them into chunks
 - Computes embeddings
 - Stores them in a persistent vector store

### 3️⃣ Run retrieval evaluation

```
python -m src.pipeline
```

### 4️⃣ Inspect results

Evaluation output is saved to:

```
outputs/reports/retrieval_report.json
```

---

## 📈 Output Example


```
{
  "average_relevance@k": 0.8,
  "average_recall@k": 0.65,
  "average_faithfulness@k": 0.72,
  "details": [...]
}

```

---

## 🔍 Why This Is Production-Ready

This project demonstrates:

 - Clear separation of **retrieval vs generation**
 - Deterministic evaluation (no LLM noise)
 - Reproducible experiments via config files
 - Extendable metric registry
 - Debug-friendly outputs

---

## 🚀 Possible Extensions

 - Integrate RAGAS for advanced retrieval diagnostics
 - Add cross-encoder reranking evaluation
 - Compare multiple embedding models
 - Add per-question error analysis reports
 - Plug in generation only after retrieval passes quality gates

---

## ✅ Summary

 - **RAG Retrieval Evaluation** is a focused, engineering-grade project that shows:

 - Deep understanding of RAG internals
 - Ability to evaluate systems beyond surface-level metrics
 - Production-oriented thinking
 - Strong foundations for scalable LLM systems

> This is the kind of work expected from an engineer who can contribute to real RAG pipelines from day one.