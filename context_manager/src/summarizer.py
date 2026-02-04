from transformers import pipeline


class Summarizer:
    def __init__(self, model_name: str, max_tokens: int):
        self.pipe = pipeline(
            "summarization",
            model=model_name,
            tokenizer=model_name,
            device_map="auto"
        )
        self.max_tokens = max_tokens

    def summarize(self, text: str) -> str:
        summary = self.pipe(
            text,
            max_length=self.max_tokens,
            min_length=30,
            do_sample=False
        )[0]["summary_text"]

        return summary
