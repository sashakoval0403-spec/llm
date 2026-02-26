import uvicorn
from app.core.logger import logger

if __name__ == "__main__":
    logger.info("Initializing local development server...")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)