from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.routes import router
from app.services.llm_service import llm_service
from app.core.config import settings
from app.core.logger import logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting API server...")
    llm_service.load_model()
    yield
    logger.info("Shutting down, clearing ML models...")
    llm_service.model = None
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan
)

app.include_router(router, prefix="/api/v1")

@app.get("/health")
def health_check():
    return {"status": "ok", "device": llm_service.device}