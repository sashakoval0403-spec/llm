from typing import List


def relevance_at_k(retrieved_chunks: List[str], ground_truth: List[str]) -> float:
    """
    Proportion of retrieved chunks that are relevant
    (i.e. contain at least one ground-truth fact).
    """
    hits = sum(
        1 for chunk in retrieved_chunks
        if any(gt in chunk for gt in ground_truth)
    )
    return hits / max(len(retrieved_chunks), 1)


def recall_at_k(retrieved_chunks: List[str], ground_truth: List[str]) -> float:
    """
    Fraction of ground-truth facts that are covered
    by the retrieved chunks.
    """
    hits = sum(
        1 for gt in ground_truth
        if any(gt in chunk for chunk in retrieved_chunks)
    )
    return hits / max(len(ground_truth), 1)


def faithfulness_at_k(retrieved_chunks: List[str], ground_truth: List[str]) -> float:
    """
    Faithfulness measures how well the retrieved context
    preserves factual content from the ground truth.

    Defined as the fraction of ground-truth facts
    that explicitly appear in the retrieved context.
    """
    if not ground_truth:
        return 0.0

    context = " ".join(retrieved_chunks).lower()

    hits = sum(
        1 for fact in ground_truth
        if fact.lower() in context
    )

    return hits / len(ground_truth)
