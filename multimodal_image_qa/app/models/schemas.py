from pydantic import BaseModel, Field

class QARequest(BaseModel):
    image_base64: str = Field(..., description="Image encoded in Base64 format")
    question: str = Field(..., example="What is the main object in this image?", max_length=500)

class QAResponse(BaseModel):
    answer: str
    inference_time_sec: float
    model_used: str