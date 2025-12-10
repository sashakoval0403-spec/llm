# 🔤 Tokenization Playground

An interactive playground that shows how an LLM converts text into tokens.  
This project helps you understand one of the most critical components of any model pipeline — **tokenization**, without which production LLM systems are impossible.

---

## 🚀 Features

### ✅ 1. Two Tokenizers Supported
- **tiktoken** (OpenAI)
- **HuggingFace AutoTokenizer** (Qwen / LLaMA / Mistral / etc.)

### ✅ 2. Token Visualization
Each token is displayed as a separate colored block:
['I', 'tried', 'to', 'prompt', 'the', 'model', 'politely', ',', 'but', 'it', 'decided', 'to', 'halluc', 'inate', 'anyway', '.']


### ✅ 3. Tokenization Insights
For example:

| Text          | Tokens |
|---------------|--------|
| model   | 1      |
| modeling | 2      |
|  remodel  | 2      |
|  remodelling  | 3      |



### ✅ 4. Decoding
Demonstrates that **tokens ≠ words**.

---

## 🧠 Why This Matters

Understanding tokenization is a core skill for any LLM engineer:

- estimating the cost of prompts  
- managing context length  
- building stable prompt templates  
- reducing hallucinations  
- ensuring consistent formatting  
- understanding differences between model families  

---

## ▶️ Run
pip install -r requirements.txt
streamlit run app.py

---

## ✅ This playground demonstrates:
- deep understanding of LLM internals  
- ability to build interactive internal tools  
- practical skills with multiple tokenizer families  
- ability to *explain* and *visualize* complex concepts — essential for ML/LLM teams
