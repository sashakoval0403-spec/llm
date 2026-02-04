from llmlingua import PromptCompressor


class ContextCompressor:
    def __init__(self, compression_ratio: float):
        self.compressor = PromptCompressor()
        self.ratio = compression_ratio

    def compress(self, text: str) -> str:
        compressed = self.compressor.compress_prompt(
            text,
            rate=self.ratio,
            force_tokens=None
        )
        return compressed["compressed_prompt"]
