from whoosh import index
from whoosh.qparser import QueryParser


class BM25Retriever:
    def __init__(self, index_dir: str, top_k: int):
        self.ix = index.open_dir(index_dir)
        self.top_k = top_k

    def retrieve(self, query: str):
        results = []
        with self.ix.searcher() as searcher:
            parser = QueryParser("content", schema=self.ix.schema)
            q = parser.parse(query)
            hits = searcher.search(q, limit=self.top_k)

            for hit in hits:
                results.append({
                    "text": hit["content"],
                    "score": hit.score,
                    "source": "bm25"
                })
        return results
