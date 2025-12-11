import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig

from config import MODEL_NAME, DEFAULT_GEN_CONFIG, USE_VLLM

try:
    from vllm import LLM, SamplingParams
except ImportError:
    LLM = None
    SamplingParams = None


class InferencePipeline:
    def __init__(self, model_name: str = MODEL_NAME, precision: str = "fp16"):
        self.use_vllm = USE_VLLM
        self.precision = precision

        if precision == "fp16":
            dtype = torch.float16
        elif precision == "fp32":
            dtype = torch.float32
        elif precision == "int8":
            dtype = None
        else:
            raise ValueError(f"Unknown precision: {precision}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.use_vllm:
            if LLM is None:
                raise ImportError("vLLM not installed but USE_VLLM=True")

            print("🚀 Using vLLM backend")
            self.model = LLM(model=model_name)

        else:
            print(f"🧱 Using HuggingFace Transformers backend ({precision})")

            if precision == "int8":
                bnb_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_enable_fp32_cpu_offload=False,
                    llm_int8_threshold=6.0
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map="auto",
                    quantization_config=bnb_config
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    dtype=dtype,
                    device_map="auto"
                )

            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer
            )

    # -------------------------------
    # PUBLIC GENERATE METHOD
    # -------------------------------
    def generate(self, prompt: str, **kwargs):
        params = {**DEFAULT_GEN_CONFIG, **kwargs}

        if self.use_vllm:
            text = self._generate_vllm(prompt, params)
        else:
            text = self._generate_hf(prompt, params)

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)

        return {
            "text": text,
            "tokens": token_ids
        }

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


from transformers import BitsAndBytesConfig
import torch

