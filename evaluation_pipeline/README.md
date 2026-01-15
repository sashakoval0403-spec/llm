# Evaluation Pipeline — Practical LLM Evaluation Framework

A **clean, extensible, and engineering-oriented evaluation pipeline** for Large Language Models, designed to demonstrate how LLMs are **validated, compared, and iterated on in real-world ML teams.**

This project focuses on **evaluation discipline**, not leaderboard chasing.
It shows the ability to design **reproducible, inspectable, and configurable evaluation workflows** — a critical skill for production LLM systems.
---

## 🚀 Project Goals

Modern LLM work is not just about training and inference —
it’s about **knowing whether a model actually got better.**

This project demonstrates:
- How to **evaluate LLM outputs systematically**
- How to compare **baseline vs fine-tuned models**
- How to combine **quantitative metrics** with **qualitative inspection**
- How to build evaluation pipelines that scale with experiments
---
## 🚀 Key Features
### ✅ Unified Evaluation Pipeline
A single evaluation interface that can:
- **Load base models or LoRA-adapted models**
- **Run evaluation across datasets or prompt suites**
- **Produce structured, machine-readable results**

Designed to plug directly into fine-tuning and inference workflows.

---

### ✅ Before / After Model Comparison
Built-in support for:
- **Baseline vs fine-tuned**
- **Model A vs Model B**
- **Adapter vs no-adapter**

This reflects how real teams validate improvements **before deployment**.

---

### ✅ Evaluation Strategy
The evaluation pipeline focuses on **reference-based text generation quality** and **human-interpretable comparisons**.
#### 📊 **Automated Metrics**
The following metrics are computed for both the baseline and fine-tuned models:
- **BLEU** — n-gram overlap with reference answers
- **ROUGE-L** — longest common subsequence
- **BERTScore (F1)** — semantic similarity using contextual embeddings

Metrics are reported side-by-side with absolute deltas to highlight changes introduced by fine-tuning.

> Due to the small size of the evaluation dataset, metric deltas may be small or zero.
> This is expected and highlights the importance of complementary qualitative analysis.

Because **not everything that matters can be reduced to a scalar.**

---
### ✅ Lightweight & Scalable
- Designed for small models and fast iteration
- No unnecessary infrastructure overhead
- Scales naturally to larger models and datasets
---

## 📁 Project Structure
```text
evaluation_pipeline/
├── data/
│   └── eval_dataset.jsonl        # {"prompt": "...", "reference": "..."}
├── outputs/
│   └── metrics.json 
├── src/
│   └── evaluation.py               # main evaluation entrypoint
├── requirements.txt
└── README.md
```

---
## 🔧 Installation
```bash
git clone https://EugeneMurzo@bitbucket.org/EugeneMurzo/llm_practice.git
cd evaluation_pipeline
```
⚠️ GPU is optional but recommended for faster evaluation.

---
## 🚀 Running Evaluation
```bash
python .\src\evaluation.py
```
The pipeline will:
- **1.** Load the base model, fine-tuned model and tokenizer
- **2.** Run evaluation prompts
- **3.** Compute metrics
- **4.** Display structured results

---
## ⚙️ How It Works
### ✅ Evaluation Script (evaluate.py)
#### Responsibilities:
- Deterministic setup
- Model loading (eval() mode, no gradients)
- Prompt execution
- Metric aggregation
- Artifact persistence

The script is intentionally explicit and readable.

---

## 📈 Why This Project Makes Me a Strong Candidate
Most candidates can train a model.
Fewer can serve it.
**Very few can evaluate it properly.**

This repository demonstrates:
### ✅ Skill Demonstration
- Designing evaluation systems, not scripts
- Understanding what to measure and why
- Balancing metrics with qualitative judgment
- Building reproducible ML workflows
- Writing clean, modular, extensible code

### ✅ Reflects Industry Reality
In real teams:
- Metrics are imperfect
- Human inspection matters
- Improvements must be justified
- Experiments must be repeatable

This project shows I understand that reality.

---

### 🧩 Possible Extensions (Future Work)
- LLM-as-a-judge evaluation
- Multi-metric aggregation
- Regression detection between runs
- Dataset versioning
- HTML / dashboard-style reports
- Integration with experiment trackers
---

## ✅ Summary
This project is a **production-minded LLM evaluation framework:**
- Not academic
- Not benchmark-chasing
- Focused on real engineering needs

Together with the fine-tuning and inference pipelines, it completes a **full, realistic LLM lifecycle** — from training to serving to evaluation.

Exactly how modern ML teams work.

---