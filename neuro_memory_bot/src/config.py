# Model for generating responses and summarization
LLM_MODEL_NAME = "llama3"  # Make sure you ran 'ollama pull llama3'
LLM_BASE_URL = "http://localhost:11434"

# Model for embeddings (free, lightweight, from HuggingFace)
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Paths to databases
CHROMA_PATH = "./data/chroma_db"
SQLITE_PATH = "./data/state.sqlite"