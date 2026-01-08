# Fine-Tuning Small LLM with LoRA / PEFT

A **practical, production-oriented fine-tuning pipeline** demonstrating how to adapt a small instruction-tuned LLM using **parameter-efficient fine-tuning (LoRA)**.

The goal of this project is **not** to maximize model quality, but to demonstrate **engineering competence**: reproducibility, correct tooling, modern fine-tuning practices, and clean experiment structure.

This setup reflects how fine-tuning is typically done in real-world ML teams: fast iteration, controlled experiments, and lightweight artifacts.

---

## 🚀 Key Features

### ✅ Parameter-Efficient Fine-Tuning (LoRA)

Fine-tuning is performed using **PEFT (LoRA adapters)**:

- Only a small subset of parameters is trained
- Base model weights remain frozen
- Output artifact is a lightweight adapter, not a full model copy

This is the standard approach for cost-efficient adaptation of LLMs in production.

---

### ✅ Small Model, Real Workflow

The project intentionally uses a **small instruction-tuned model**:

- Low hardware requirements
- Fast iteration cycle
- Focus on correctness of the pipeline, not brute-force scale

The same code structure scales directly to larger models.

---

### ✅ Reproducible Training

Best practices are enforced explicitly:

- Fixed random seed
- All hyperparameters stored in YAML config
- Training arguments saved with outputs
- Deterministic dataset loading

---

### ✅ Mixed Precision Training

Supports modern training setups:

- `fp16` or `bf16` mixed precision
- Memory-efficient training via `bitsandbytes`
- Compatible with consumer-grade GPUs

---

### ✅ Before / After Evaluation

A dedicated notebook compares model behavior:

- **Before fine-tuning**
- **After applying the LoRA adapter**

This makes the effect of fine-tuning explicit and inspectable.

---

## 📁 Project Structure

```text
fine_tune_lora_peft/
├── data/
│   └── small_dataset.jsonl        # {"prompt": "...", "completion": "..."}
├── notebooks/
│   └── 01_before_after_eval.ipynb
├── src/
│   ├── train.py                   # main training script
│   ├── finetune_utils.py          # seed, config I/O, eval helpers
│   └── collators.py               # causal LM data collator
├── configs/
│   └── training_config.yaml
├── outputs/                       # LoRA adapters and configs (generated)
├── requirements.txt
└── README.md
```

---

## 🔧 Installation

### 1. Clone the repository

```bash
git clone 
cd fine_tune_lora_peft
```
### 2. Install dependencies
⚠️ Notes:
- **GPU is strongly recommended**
- **`bitsandbytes` requires CUDA**
---
## 🚀 Running the Training
```bash
accelerate config
accelerate launch src/train.py --config configs/training_config.yaml
```
The training script will:
- **1. Load the base model and tokenizer**
- **2. Attach LoRA adapters via PEFT**
- **3. Train only adapter parameters**
- **4. Save all artifacts to `outputs/`**
---
## 📊 Before / After Evaluation
Launch the notebook:
```bash
jupyter notebook notebooks/01_before_after_eval.ipynb
```

The notebook demonstrates:
- **Baseline model outputs**
- **Fine-tuned model outputs**
- **Qualitative comparison of behavior**

This mirrors how early-stage fine-tuning is typically validated in practice.

---
## ⚙️ How It Works
### ✅ 1. Config-Driven Training

All hyperparameters live in `training_config.yaml`:
- **Base model**
- **LoRA configuration**
- **Optimizer and scheduler**
- **Precision and batch sizes**

This allows safe iteration without code changes.

### ✅ 2. Training Script (`train.py`)

Responsibilities:
- **Seed initialization**
- **Model and tokenizer loading**
- **LoRA adapter attachment**
- **Training loop**
- **Artifact persistence**

The script is intentionally explicit and transparent.

### ✅ 3. Outputs (`outputs/`)

Each run produces:
- **LoRA adapter weights**
- **Adapter configuration**
- **Training arguments**
- **Auto-generated HF-compatible model card**

These artifacts are ready for inference or publication.

---
## 📈 Why This Project Makes Me a Strong Candidate
This repository demonstrates **real-world fine-tuning skills**, not academic experimentation.
### ✅ Skill Demonstration
- **Parameter-efficient fine-tuning (LoRA / PEFT)**
- **Modern LLM training stack**
- **Reproducible ML workflows**
- **Mixed-precision training**
- **Clean experiment structure**
- **Evaluation discipline (before/after comparison)**

### ✅ Reflects Industry Practice
In real teams, engineers:
- **Prefer adapters to full fine-tuning**
- **Track experiments and configs**
- **Validate changes qualitatively before scaling**
- **Optimize for cost and iteration speed**

This project mirrors those workflows.

### 🧩 Possible Extensions (Future Work)
- **QLoRA (4-bit fine-tuning)**
- **Automated evaluation metrics**
- **Multi-dataset training**
- **Adapter merging and inference integration**
- **Adapter versioning and registry**
- **Distributed training via Accelerate**

### ✅ Summary
This project is a **focused, realistic fine-tuning pipeline:**
- **Small model, correct workflow**
- **LoRA / PEFT done properly**
- **Reproducible and inspectable**
- **Ready for scaling and extension**

It demonstrates **engineering maturity**, not just the ability to run a training script.


