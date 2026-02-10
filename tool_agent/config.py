import torch


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 256

TEMPERATURE = 0.7
TOP_P = 0.9
DO_SAMPLE = True
