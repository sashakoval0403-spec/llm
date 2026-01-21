from .metrics import relevance_at_k, recall_at_k, faithfulness_at_k


class RetrievalEvaluator:
    def evaluate(self, retrieved_docs, ground_truth):
        retrieved_texts = [d.page_content for d in retrieved_docs]

        return {
            "relevance@k": relevance_at_k(retrieved_texts, ground_truth),
            "recall@k": recall_at_k(retrieved_texts, ground_truth),
            "faithfulness@k": faithfulness_at_k(retrieved_texts, ground_truth),
        }

