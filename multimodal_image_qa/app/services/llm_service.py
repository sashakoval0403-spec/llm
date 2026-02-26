import time
import torch
from transformers import AutoProcessor, Blip2ForConditionalGeneration, BitsAndBytesConfig
from app.core.config import settings
from app.core.logger import logger
from PIL import Image


class MultiModalService:
    def __init__(self):
        self.processor = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self):
        logger.info(f"Loading BLIP-2 model ({settings.MODEL_ID}) on {self.device}...")

        quantization_config = None
        if settings.LOAD_IN_8BIT and self.device == "cuda":
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True
            )

        self.processor = AutoProcessor.from_pretrained(settings.MODEL_ID)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            settings.MODEL_ID,
            quantization_config=quantization_config,
            device_map="auto" if self.device == "cuda" else None
        )

        if self.device == "cpu":
            # Fallback to float32 for stability when running on CPU
            self.model.to(torch.float32)

        logger.info("Model loaded successfully!")

    def generate_answer(self, image: Image.Image, question: str) -> tuple[str, float]:
        start_time = time.time()

        # BLIP-2 prompt format: "Question: {} Answer:"
        prompt = f"Question: {question} Answer:"

        inputs = self.processor(image, text=prompt, return_tensors="pt").to(self.device)

        # Ensure image tensors are in half-precision (float16) for 8-bit mode
        if settings.LOAD_IN_8BIT and self.device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=settings.MAX_NEW_TOKENS,
                do_sample=False
            )

        answer = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

        inference_time = round(time.time() - start_time, 2)
        return answer, inference_time


llm_service = MultiModalService()
