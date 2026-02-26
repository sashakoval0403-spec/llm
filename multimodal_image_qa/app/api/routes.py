from fastapi import APIRouter, HTTPException
from app.models.schemas import QARequest, QAResponse
from app.services.llm_service import llm_service
from app.core.config import settings
from app.utils.image_utils import process_base64_image
from app.core.logger import logger

router = APIRouter()


@router.post("/ask", response_model=QAResponse)
async def ask_question(request: QARequest):
    try:
        image = process_base64_image(request.image_base64)
    except ValueError as e:
        logger.error(f"Image processing error: {e}")
        raise HTTPException(status_code=400, detail="Invalid Base64 image")

    try:
        answer, inference_time = llm_service.generate_answer(image, request.question)

        return QAResponse(
            answer=answer,
            inference_time_sec=inference_time,
            model_used=settings.MODEL_ID
        )
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Internal ML model error")