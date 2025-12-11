# Latency & Throughput Benchmark — Production-Grade LLM Performance

This project benchmarks LLM inference to **understand latency and throughput** under different configurations — batch sizes, precision (FP16 / INT8), and quantization strategies.

---

## 🚀 Features

### ✅ Flexible Benchmarking
- Measure **tokens/sec** rather than raw wall-clock time  
- Supports multiple **batch sizes**  
- Supports multiple **precision modes** (FP32,FP16, INT8)  
- Records **latency per batch**  

### ✅ Production Awareness
- Warm-up iterations to avoid cold-start bias  
- Reuses InferencePipeline from your production-grade project
---

## 📈 Example Output

| Precision | Batch Size | Latency (ms) | Tokens/sec       |
|-----------|------------|--------------|------------------|
| fp32      | 1          | 3250.34    | 29.23|
| fp32      | 2          | 7576.95        | 29.04          |
| fp32      | 4          | 17913.58         | 29.20        |
| fp16      | 1          | 5871.16         | 34.06         |
| fp16      | 2          | 9924.42        | 33.45          |
| fp16      | 4          | 16437.13        |  30.48         |

---

## ▶️ Run
pip install -r requirements.txt
python benchmark.py


---

## ✅ Applied Skills in This Project

This project demonstrates that I:

- Understand **real-world inference bottlenecks**  
- Can measure and report **tokens/sec** correctly  
- Know how to **tune models for production**  
- Can build **repeatable, modular benchmarks**  

It clearly separates **engineering skill** from just running a model.
