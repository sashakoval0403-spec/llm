# Custom Chat Model — Multi-Turn Fine-Tuning with LoRA
A clean, **multi-turn chat fine-tune pipeline** designed to demonstrate core LLM engineering skills: data preparation, chat-style history handling, LoRA adapters, configurable training, and Hugging Face `Trainer` integration.

This repository shows that you can **fine-tune a large language model for interactive dialogue**, maintaining conversation history, with **production-grade structure and best practices**.

---

## 🚀 Key Features

### ✅ Chat-Style Multi-Turn Fine-Tune
- Stores chat history as a list of messages

```
[
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]

```
- Supports training with LoRA adapters for parameter-efficient fine-tuning
- Preserves context across multiple turns

### ✅ Hugging Face Trainer Integration
- Uses `transformers.Trainer` for training and evaluation
- Modular **data collator** for chat-style sequences
- Training and evaluation configuration separated in `configs/training_config.yaml`

### ✅ Data Handling Best Practices
- `data_utils.py` handles multi-turn JSONL → model-ready format
- Flexible tokenization for chat sequences
- Configurable maximum sequence length
- Deterministic behavior via seed

### ✅ Production-Ready Structure
```custom_chat_model/
 ├── data/                  # JSONL chat datasets
 ├── src/
 │   ├── train.py           # Training script
 │   ├── data_utils.py      # Chat dataset loader & processor
 │   ├── collators.py       # Multi-turn chat data collator
 │   └── finetune_utils.py  # Seed, config I/O, helper functions
 ├── configs/
 │   └── training_config.yaml
 └── outputs/               # Saved LoRA models and checkpoints
```

---

## 🔧 Installation
### 1. Clone the project
```bash
git clone https://EugeneMurzo@bitbucket.org/EugeneMurzo/llm_practice.git
cd custom_chat_model
```
### 2. Install dependencies
```bash
pip install -r requirements.txt
```
### ⚠️ Note about GPU/Windows
- LoRA fine-tuning and FP16 training require GPU
- On Windows, use **WSL2** or **Docker** + **NVIDIA runtime**

---

## ▶️ Running Training
```bash
python src/train.py --config configs/training_config.yaml
```
The script:
- Loads dataset from `data/small_chat_dataset.jsonl`
- Prepares the tokenizer and model (LoRA on top of a base LLM)
- Runs multi-turn fine-tune via `Trainer`
- Saves checkpoints and final LoRA adapters to `outputs/`

---

## 📈 How It Works
### 1. Data Preparation (`data_utils.py`)
- Loads JSONL dataset
- Converts chat history → flat token sequences for causal LM training

### 2. Data Collation (`collators.py`)
- Pads sequences
- Maintains turn separation for multi-turn context
- Handles labels for supervised fine-tune

### 3. LoRA Integration (`train.py`)
- Wraps base model with LoRA adapters
- Only trains a subset of parameters (parameter-efficient)

### 4. Trainer Integration
- Hugging Face `Trainer` orchestrates training
- Optimizer, scheduler, and training loop are automatically managed

---

## 🧩 Future Work / Extensions
- Implement **automatic evaluation metrics** using `evaluate`
- Add **prompt templates** and conversation formatting
- Integrate **streaming generation** for interactive chat
- Experiment with **quantization / GGUF / GPTQ** for deployment
- Batch inference and caching for high-throughput evaluation

---

## 📌 Why This Project Demonstrates Engineering Strength
This repository shows:
- Ability to **design a production-style LLM fine-tune pipeline**
- Knowledge of **multi-turn dialogue handling** and context preservation
- Practical **parameter-efficient training** with LoRA
- Clear separation of **data, training, and evaluation logic**
- Awareness of **hardware limitations**, GPU/FP16 usage, and deployment constraints

---

## ✅ Summary
**Custom Chat Model is a mini production-ready chat fine-tune pipeline:**
- Multi-turn dialogue handling
- LoRA adapters
- Hugging Face Trainer integration
- Configurable, modular, and reproducible
- Prepared for evaluation and future enhancements
Exactly the kind of work **real LLM/ML teams expect** from an engineer.

---