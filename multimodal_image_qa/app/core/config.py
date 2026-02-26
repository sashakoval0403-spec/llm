from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Lightweight Image QA Bot (BLIP-2)"
    VERSION: str = "1.1.0"
    # Optimal model for mid-range GPUs (around 6-8 GB VRAM)
    MODEL_ID: str = "Salesforce/blip2-opt-2.7b"
    # 8-bit quantization (performs faster locally than 4-bit)
    LOAD_IN_8BIT: bool = True
    MAX_NEW_TOKENS: int = 150

    class Config:
        env_file = ".env"

settings = Settings()