import tiktoken
from transformers import AutoTokenizer
from config import MODEL_NAME, USE_TIKTOKEN

class UnifiedTokenizer:
    def __init__(self):
        if USE_TIKTOKEN:
            self.backend = "tiktoken"
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        else:
            self.backend = "hf"
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encode(self, text: str):
        if self.backend == "tiktoken":
            ids = self.tokenizer.encode(text)
            return ids, [self.tokenizer.decode([i]) for i in ids]
        else:
            tokens = self.tokenizer(text, add_special_tokens=False)
            ids = tokens.input_ids
            decoded = [self.tokenizer.decode([i]) for i in ids]
            return ids, decoded

    def decode(self, ids):
        if self.backend == "tiktoken":
            return self.tokenizer.decode(ids)
        else:
            return self.tokenizer.decode(ids)
