from dataclasses import dataclass
from typing import List, Dict


@dataclass
class DataCollatorForCausalLM:
    tokenizer: any
    max_length: int = 512

    def __call__(self, batch: List[Dict]):
        texts = [
            (ex["prompt"] + " " + ex["completion"]).strip()
            if "prompt" in ex else ex["text"]
            for ex in batch
        ]

        enc = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt"
        )

        enc["labels"] = enc["input_ids"].clone()
        return enc
