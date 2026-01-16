from typing import List
from transformers import PreTrainedTokenizerBase
import torch

class ChatDataCollator:
    """
    Collator for multi-turn chat dataset.
    Converts a list of {'history': [...], 'response': '...'} into input_ids + labels
    for a causal LM.
    """
    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[dict]):
        input_ids_list = []
        labels_list = []

        for item in batch:
            # Collect history into a ChatML string
            full_text = ""
            for turn in item["history"]:
                role = turn["role"]
                content = turn["content"]
                if role == "user":
                    full_text += f"<|user|>{content}\n"
                else:
                    full_text += f"<|assistant|>{content}\n"
            # Add the model's response at the end
            full_text += f"<|assistant|>{item['response']}"

            # Tokenization
            encodings = self.tokenizer(
                full_text,
                truncation=True,
                max_length=self.max_length,
                padding="max_length"
            )

            input_ids = encodings["input_ids"]
            labels = input_ids.copy()  # causal LM: predict all tokens

            input_ids_list.append(torch.tensor(input_ids))
            labels_list.append(torch.tensor(labels))

        batch_inputs = {
            "input_ids": torch.stack(input_ids_list),
            "labels": torch.stack(labels_list)
        }

        return batch_inputs
