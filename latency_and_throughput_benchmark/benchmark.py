import time
import torch
from inference import InferencePipeline
from config import MODEL_NAME

PROMPTS = [
    "Explain the difference between supervised and unsupervised learning.",
    "Write a short poem about machine intelligence.",
    "Why is batch size important in training neural networks?"
]

PRECISIONS = ["fp32", "fp16", "int8"]

BATCH_SIZES = [1, 2, 4]


def measure(fn):
    """Universal timing function for GPU and CPU."""
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        out = fn()
        end.record()

        torch.cuda.synchronize()
        ms = start.elapsed_time(end)

    else:
        start = time.perf_counter()
        out = fn()
        ms = (time.perf_counter() - start) * 1000

    return out, ms


def run_benchmark(llm, prompts, batch_size: int):
    """Generate text for given prompts and batch size."""
    batched = prompts[:batch_size]

    # generation function
    def fn():
        return [llm.generate(p) for p in batched]

    outputs, elapsed_ms = measure(fn)

    # Calculate number of generated tokens
    total_tokens = 0
    for out in outputs:
        total_tokens += len(out["tokens"])

    tokens_per_sec = (total_tokens / (elapsed_ms / 1000)) if total_tokens > 0 else 0

    return elapsed_ms, total_tokens, tokens_per_sec


def benchmark():
    print("\n==============================")
    print("🔬 LLM Latency & Throughput Benchmark")
    print(f"Model: {MODEL_NAME}")
    print("==============================\n")

    for precision in PRECISIONS:
        # fp16 only works on GPU
        if precision == "fp16" and not torch.cuda.is_available():
            print(f"⚠️ Skipping fp16 (no CUDA available)")
            continue

        print(f"\n=== Precision: {precision} ===")

        llm = InferencePipeline(model_name=MODEL_NAME, precision=precision)

        # Warmup
        print("🔥 Warmup...")
        llm.generate("Warmup prompt for model initialization.")

        for batch in BATCH_SIZES:
            elapsed_ms, total_tokens, tps = run_benchmark(llm, PROMPTS, batch)

            print(f"\nBatch size: {batch}")
            print(f"Latency: {elapsed_ms:.2f} ms")
            print(f"Generated tokens: {total_tokens}")
            print(f"Throughput: {tps:.2f} tokens/sec")

        print("\n------------------------------")

    print("\n✅ Benchmark complete.\n")


if __name__ == "__main__":
    benchmark()
