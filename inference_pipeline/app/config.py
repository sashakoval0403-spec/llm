MODEL_NAME = "Qwen/Qwen2.5-1.5B"

USE_VLLM = False

DEFAULT_GEN_CONFIG = {
    "max_new_tokens": 200,
    "temperature": 0.7,
    "top_p": 0.9,
    "do_sample": True
}
