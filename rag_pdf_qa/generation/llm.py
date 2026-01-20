import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .utils import load_config


class LocalLLM:
    def __init__(self):
        cfg = load_config("configs/rag_config.yaml")
        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg["base_model"],
            use_fast=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"],
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.model.eval()
        self.max_new_tokens = cfg["max_new_tokens"]

    @torch.no_grad()
    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False
        )
        return self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )
