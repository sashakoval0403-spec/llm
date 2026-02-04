from .tokenizer_utils import Tokenizer
from .summarizer import Summarizer
from .compressor import ContextCompressor


class ContextManager:
    def __init__(
        self,
        max_tokens: int,
        summary_trigger_tokens: int,
        summary_max_tokens: int,
        sliding_window_overlap: int,
        compression_ratio: float,
        model_name: str,
        summary_model_name: str,
    ):
        self.tokenizer = Tokenizer(model_name)
        self.summarizer = Summarizer(summary_model_name, summary_max_tokens)
        self.compressor = ContextCompressor(compression_ratio)

        self.max_tokens = max_tokens
        self.summary_trigger_tokens = summary_trigger_tokens
        self.sliding_window_overlap = sliding_window_overlap

        self.context = []

    def _total_tokens(self):
        return self.tokenizer.count_tokens("\n".join(self.context))

    def add_turn(self, text: str):
        self.context.append(text)

        if self._total_tokens() > self.summary_trigger_tokens:
            self._summarize_old_context()

        if self._total_tokens() > self.max_tokens:
            self._compress_context()

    def _summarize_old_context(self):
        old_part = "\n".join(self.context[:-5])  # summarize everything except the last 5 messages.
        summary = self.summarizer.summarize(old_part)

        self.context = [f"[SUMMARY]\n{summary}"] + self.context[-5:]

    def _compress_context(self):
        full_text = "\n".join(self.context)
        compressed = self.compressor.compress(full_text)

        self.context = [compressed]

    def get_context(self):
        return "\n".join(self.context)
