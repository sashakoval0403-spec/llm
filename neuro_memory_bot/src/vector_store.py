from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config import CHROMA_PATH, EMBEDDING_MODEL_NAME


class LongTermMemory:
    def __init__(self):
        # Initialize local embeddings (runs on CPU)
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

        # Connecting to the vector database
        self.vector_db = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=self.embeddings,
            collection_name="summarized_memories"
        )

    def search(self, query: str, k: int = 3) -> str:
        """Search for relevant memories"""
        results = self.vector_db.similarity_search(query, k=k)
        if not results:
            return "No relevant past memories found."

        # Combine retrieved facts into a single string
        return "\n".join([f"- {doc.page_content}" for doc in results])

    def add_memory(self, summary: str):
        """Store a compressed fact instead of raw chat history"""
        doc = Document(page_content=summary, metadata={"source": "conversation_summary"})
        self.vector_db.add_documents([doc])