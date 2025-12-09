# Inference Pipeline — Production-Grade LLM Serving

A clean, extensible, and realistic **LLM inference pipeline** designed to demonstrate core skills required from an LLM/ML engineer: model loading, text generation, configurable inference, backend abstraction (Transformers/vLLM), and API/CLI integration.

This project shows not only the ability to "run a model" — but the ability to build **production-ready infrastructure**, understand best practices, and design systems that scale.

---

## 🚀 Key Features

### ✅ Unified Inference Interface

A single `InferencePipeline` that can load models via:

* **Hugging Face Transformers** (CPU/GPU)
* **vLLM** (high‑performance GPU inference)

Switch by changing one flag in `config.py`:

```python
USE_VLLM = True  # or False
```

### ✅ FastAPI REST API

A clean `/generate` endpoint:

```
POST /generate
{
  "prompt": "Hello",
  "max_new_tokens": 200,
  "temperature": 0.7
}
```

### ✅ CLI Chat Interface

Run a terminal chat client with:

```
python -m app.cli_chat
```

### ✅ Best Practices Implemented

* Structured config
* Model warmup
* Sensible generation defaults
* GPU/CPU fallbacks
* Clean abstraction between model backend and API/UI
* Production-ready project structure

---

## 📁 Project Structure

```
app/
 ├── api.py          # FastAPI server
 ├── cli_chat.py     # CLI chat client
 ├── inference.py    # Unified inference pipeline
 ├── config.py       # Config flags and defaults
 └── __init__.py
requirements.txt
README.md
```

---

## 🔧 Installation

### 1. Clone the project

```
git clone https://EugeneMurzo@bitbucket.org/EugeneMurzo/llm_practice.git
cd inference_pipeline
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

⚠️ **Note about Windows:**

* `vLLM` does **not** run on Windows.
* Use **WSL2**, **Linux**, or **Docker + NVIDIA runtime** for GPU inference.

---

## 🚀 Running the Project

### ▶️ Start the REST API

```
uvicorn app.api:app --reload
```

API docs will be available at:

```
http://localhost:8000/docs
```

### ▶️ Run the CLI Chat

```
python -m app.cli_chat
```

---

## ⚙️ How It Works

### ✅ 1. Config (`config.py`)

Controls:

* Model name
* Default generation parameters
* Backend selection (`USE_VLLM = True/False`)

### ✅ 2. Inference Pipeline (`inference.py`)

Based on config, it loads:

* `AutoTokenizer` + `AutoModelForCausalLM` + HF `pipeline`
  **or**
* `vLLM.LLM` for high-throughput inference

The `generate()` method normalizes parameters and returns clean text.

### ✅ 3. API / CLI Layers

* FastAPI exposes generation as HTTP endpoint
* CLI enables interactive local chat

Both rely on the same inference backend → clean separation, easy extension.

---

## 📈 Why This Project Makes Me a Strong Candidate

This repository demonstrates **practical, production-relevant skills** companies expect from an LLM or ML Engineer.

### ✅ Skill Demonstration

* Ability to design and implement **inference systems**
* Experience with **LLM runtimes** (Hugging Face, vLLM)
* Understanding of **generation parameters** and sampling control
* Building **REST APIs** for LLM services
* **CLI tooling** for debugging & dev workflows
* Writing **clean, modular, extensible** Python code
* Knowing **GPU vs CPU constraints** and real-world deployment considerations

### ✅ Reflects Real Industry Work

In real teams, engineers:

* Switch between runtimes (Transformers, vLLM)
* Wrap inference into APIs
* Manage configs & caching
* Optimize for latency and throughput
* Build tools for internal testing (CLI, scripts)

This project shows I can do all of that.

### ✅ Demonstrates Engineering Judgement

Choosing proper abstraction layers, preparing for scaling, providing multiple interfaces, and structuring the codebase like a real service — all of this shows maturity and readiness for real work.

---

## 🧩 Possible Extensions (Future Work)

To show even more capability, the project can be expanded with:

* Token streaming over SSE/WebSockets
* Prompt templates + chat-history formatting
* Quantization (GGUF, GPTQ, AWQ)
* Batch inference
* Caching / KV-Cache reuse
* Docker image for GPU deployment
* Load testing + benchmarks (Transformers vs vLLM)



---

## ✅ Summary

This project is a **miniature production inference service**:

* Clean design
* Unified pipeline
* API + CLI
* Configurable generation
* Multiple backends
* Production engineering mindset

Exactly the kind of work real LLM/ML teams do.
