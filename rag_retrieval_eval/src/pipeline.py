from .utils import load_config, read_jsonl, save_json
from .retriever import Retriever
from .evaluator import RetrievalEvaluator


def run():
    cfg = load_config("configs/eval_config.yaml")

    retriever = Retriever(
        vectorstore_dir=cfg["vectorstore_dir"],
        embedding_model=cfg["embedding_model"],
        top_k=cfg["top_k"]
    )

    evaluator = RetrievalEvaluator()

    results = []

    for sample in read_jsonl(cfg["data"]["questions_path"]):
        docs = retriever.retrieve(sample["question"])
        metrics = evaluator.evaluate(docs, sample["ground_truth"])

        results.append({
            "question": sample["question"],
            "metrics": metrics
        })

    save_json(cfg["output_report"], {
        "average_relevance@k": sum(
            r["metrics"]["relevance@k"] for r in results
        ) / len(results),

        "average_recall@k": sum(
            r["metrics"]["recall@k"] for r in results
        ) / len(results),

        "average_faithfulness@k": sum(
            r["metrics"]["faithfulness@k"] for r in results
        ) / len(results),

        "details": results
    })


if __name__ == "__main__":
    run()
