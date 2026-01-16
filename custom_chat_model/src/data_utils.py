from typing import List, Dict

from datasets import load_dataset



def load_chat_dataset(path: str):
    """
    Loads a multi-turn chat as an HF Dataset.
    No tokenization is done here.
    """
    return load_dataset(
        "json",
        data_files=path,
        split="train"
    )


def chat_to_text(history: List[Dict], response: str) -> str:
    """
    Converts chat history into a single text in ChatML style:
    <|user|> ... <|assistant|> ...
    """
    chat_text = ""
    for turn in history:
        role = turn["role"]
        content = turn["content"]
        if role == "user":
            chat_text += f"<|user|>{content}<|end|>"
        elif role == "assistant":
            chat_text += f"<|assistant|>{content}<|end|>"
    chat_text += f"<|assistant|>{response}<|end|>"
    return chat_text
