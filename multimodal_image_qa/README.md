# 🧠 Multimodal Image QA Bot

Production-style **Vision-Language API** that answers questions about images using a multimodal LLM.

Supports:

* image understanding
* natural language questions
* optimized inference
* production-ready API

---
## 🚀 Demo

Example request:
```bash
POST /api/v1/ask
```

Input:
```
{
  "image_base64": "...",
  "question": "What is happening in this image?"
}
```

Output:
```
{
  "answer": "A dog is running through the snow.",
  "inference_time_sec": 1.84,
  "model_used": "Salesforce/blip2-opt-2.7b"
}
```

---
## 🧩 Problem This Project Solves

Modern applications increasingly need **multimodal intelligence**.

Examples:
* AI copilots
* document analysis
* robotics
* accessibility tools
* visual search
* security monitoring

This project demonstrates how to build a **real-world multimodal LLM service**.

---
## 🏗 Architecture

```
Client
  │
  ▼
FastAPI REST API
  │
  ▼
Inference Service
  │
  ├── Vision-Language Model (BLIP-2)
  ├── Image Processor
  └── Token Generator
  │
  ▼
Response
```

Key principles:

* clean architecture
* production ML loading
* GPU optimization
* modular services

---
## 📁 Project Structure

```
image-qa-bot/
│
├── app/
│   ├── api/              # REST endpoints
│   ├── core/             # config + logging
│   ├── models/           # Pydantic schemas
│   ├── services/         # ML inference logic
│   └── utils/            # image processing
│
├── run.py                # local dev server
├── checker.py            # client test script
└── requirements.txt
```

This structure mirrors **production ML services** used in industry.

---
## 🧠 Model

The system uses:

`BLIP-2`

Specifically:
`Salesforce/blip2-opt-2.7b`

Capabilities:

* image understanding
* language reasoning
* zero-shot question answering

---
## ⚙️ Key Features

### Multimodal reasoning

The model processes:

`image + question → answer`

---
### Efficient inference

Supports:
* GPU
* 8-bit quantization
* CPU fallback

This makes the system runnable on **consumer hardware**.

---
### Production API

FastAPI provides:

* validation
* error handling
* health checks
* typed responses

---
### Base64 Image Transport

Images are sent via Base64 instead of filesystem storage.

Benefits:

* stateless API
* easier cloud deployment
* works with browsers and mobile apps

---
### Configurable Models

The model can be swapped via configuration:

`MODEL_ID = "Salesforce/blip2-opt-2.7b"`

* This allows easy experimentation with:
* BLIP
* LLaVA
* Kosmos
* other multimodal models


---
## 🔬 How the Pipeline Works

### Step 1 — Request arrives

Client sends:

`image + question`


---
### Step 2 — Image decoding

Base64 → bytes → PIL image.


---
### Step 3 — Preprocessing

Processor converts inputs into tensors.

```
pixel_values
input_ids
attention_mask
```

---
### Step 4 — Multimodal reasoning

The model performs cross-attention between:

* visual tokens
* language tokens


---
### Step 5 — Text generation

Decoder produces the answer.


---
### Step 6 — Response

API returns structured JSON.


---
## 📊 Performance Considerations

The project includes several optimizations:

### Quantization
`load_in_8bit=True`

Reduces VRAM usage dramatically.

---

### Lazy model loading

Model loads once at startup.

### Device auto-selection

`CUDA → GPU
else → CPU`

---
## 🧪 Testing

Run local API

`python run.py`

Test request

`python checker.py`

### Example result

```
Question: Describe the image
Answer: A group of people hiking in the mountains
Time: 1.83 sec
```
---

## 🧰 Tech Stack

Core libraries:

* FastAPI
* PyTorch
* Transformers
* BitsAndBytes
* Pillow

Architecture tools:

* Pydantic
* Uvicorn
* structured logging

---

## 🔍 Why This Project Matters

This repository demonstrates real ML engineering skills:

* serving LLMs multimodal pipelines
* production API design
* model optimization
* structured project architecture

These are **exactly the skills used in modern AI products**.