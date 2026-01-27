import faiss
import numpy as np
from pathlib import Path

from .embeddings import EmbeddingModel


class SemanticRetriever:
    def __init__(self, index_dir: str, model_name: str, top_k: int):
        self.index = faiss.read_index(str(Path(index_dir) / "faiss.index"))
        self.texts = np.load(Path(index_dir) / "texts.npy", allow_pickle=True)
        self.model = EmbeddingModel(model_name)
        self.top_k = top_k

    def retrieve(self, query: str):
        q_emb = self.model.encode([query]).astype("float32")
        scores, ids = self.index.search(q_emb, self.top_k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            results.append({
                "text": self.texts[idx],
                "score": float(score),
                "source": "semantic"
            })
        return results
