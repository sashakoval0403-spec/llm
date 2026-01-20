from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from generation.utils import load_config


class Retriever:
    def __init__(self):
        cfg = load_config("configs/rag_config.yaml")
        self.top_k = cfg["top_k"]
        self.embeddings = HuggingFaceEmbeddings(
            model_name=cfg["embedding_model"]
        )
        self.db = Chroma(
            persist_directory=cfg["vectorstore_dir"],
            embedding_function=self.embeddings
        )

    def search(self, query: str):
        results = self.db.similarity_search_with_score(
            query, k=self.top_k
        )
        return [
            {
                "text": doc.page_content,
                "score": score,
                "metadata": doc.metadata
            }
            for doc, score in results
        ]