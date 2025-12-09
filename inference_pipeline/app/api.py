from fastapi import FastAPI
from pydantic import BaseModel
from .inference import InferencePipeline

app = FastAPI(title="LLM Inference API", version="1.0")
llm = InferencePipeline()

class GenerationRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 200
    temperature: float = 0.7
    top_p: float = 0.9

@app.post("/generate")
def generate(req: GenerationRequest):
    text = llm.generate(
        req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p
    )
    return {"response": text}
