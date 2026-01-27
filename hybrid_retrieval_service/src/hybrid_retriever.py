from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever


class HybridRetriever:
    def __init__(self, cfg):
        self.mode = cfg["hybrid"]["mode"]
        self.alpha = cfg["hybrid"]["alpha"]

        self.bm25 = BM25Retriever(cfg["bm25_index_dir"], cfg["top_k"])
        self.semantic = SemanticRetriever(
            cfg["faiss_index_dir"],
            cfg["embedding_model"],
            cfg["top_k"]
        )

    def retrieve(self, query: str):
        if self.mode == "bm25":
            return self.bm25.retrieve(query)

        if self.mode == "semantic":
            return self.semantic.retrieve(query)

        # Fusion mode
        bm25_results = self.bm25.retrieve(query)
        sem_results = self.semantic.retrieve(query)

        combined = {}

        for r in bm25_results:
            combined[r["text"]] = combined.get(r["text"], 0) + (1 - self.alpha) * r["score"]

        for r in sem_results:
            combined[r["text"]] = combined.get(r["text"], 0) + self.alpha * r["score"]

        reranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)

        return [{"text": t, "score": s, "source": "hybrid"} for t, s in reranked[:5]]
