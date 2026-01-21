from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


class Retriever:
    def __init__(self, vectorstore_dir: str, embedding_model: str, top_k: int):
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.store = Chroma(
            persist_directory=vectorstore_dir,
            embedding_function=self.embeddings
        )
        self.top_k = top_k

    def retrieve(self, query: str):
        return self.store.similarity_search(query, k=self.top_k)
