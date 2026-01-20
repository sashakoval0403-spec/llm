from .retriever import Retriever
from generation.llm import LocalLLM


PROMPT_TEMPLATE = """
You are a QA assistant.
Answer ONLY using the context below.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""


class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.llm = LocalLLM()
    def run(self, question: str):
        retrieved = self.retriever.search(question)
        context = "\n\n".join(
            f"[{r['metadata']['source']} | score={r['score']:.4f}]\n{r['text']}"
            for r in retrieved
        )
        prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )
        answer = self.llm.generate(prompt)
        return {
            "question": question,
            "answer": answer,
            "sources": retrieved
        }


if __name__ == "__main__":
    rag = RAGPipeline()
    result = rag.run("What is this document about?")
    print(result["answer"])
