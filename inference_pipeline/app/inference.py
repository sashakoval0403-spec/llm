import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
# from vllm import LLM, SamplingParams

from .config import MODEL_NAME, DEFAULT_GEN_CONFIG, USE_VLLM


class InferencePipeline:
    def __init__(self, model_name: str = MODEL_NAME):
        self.use_vllm = USE_VLLM

        if self.use_vllm:
            print("🚀 Using vLLM backend")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = LLM(model=model_name)
        else:
            print("🧱 Using HuggingFace transformers backend")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer
            )

    def generate(self, prompt: str, **kwargs):
        params = {**DEFAULT_GEN_CONFIG, **kwargs}

        if self.use_vllm:
            return self._generate_vllm(prompt, params)
        else:
            return self._generate_hf(prompt, params)

    # ---------------------------
    # HF backend
    # ---------------------------
    def _generate_hf(self, prompt, params):
        output = self.pipe(prompt, **params)
        return output[0]["generated_text"].replace(prompt, "").strip()

    # ---------------------------
    # vLLM backend
    # ---------------------------
    def _generate_vllm(self, prompt, params):
        sampling = SamplingParams(
            max_tokens=params["max_new_tokens"],
            temperature=params["temperature"],
            top_p=params["top_p"]
        )

        outputs = self.model.generate(prompt, sampling_params=sampling)
        return outputs[0].outputs[0].text.strip()
