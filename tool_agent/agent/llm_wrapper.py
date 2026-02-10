from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from tool_agent import config

print(f"Loading model {config.MODEL_NAME} on {config.DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    config.MODEL_NAME,
    torch_dtype=config.DTYPE,
    device_map="auto" if config.DEVICE=="cuda" else None
)
model.eval()

def generate(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=config.MAX_INPUT_TOKENS)
    input_ids = inputs["input_ids"].to(config.DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            do_sample=config.DO_SAMPLE,
            top_p=config.TOP_P
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text
