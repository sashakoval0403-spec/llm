from .utils import load_config
from .hybrid_retriever import HybridRetriever


def main():
    cfg = load_config("configs/retrieval_config.yaml")
    retriever = HybridRetriever(cfg)

    while True:
        query = input("\nEnter query: ")
        results = retriever.retrieve(query)

        for r in results:
            print(f"[{r['source']}] {r['score']:.3f} → {r['text'][:120]}...")


if __name__ == "__main__":
    main()
