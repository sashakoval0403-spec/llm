from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from .utils import load_config


def ingest():
    cfg = load_config("configs/eval_config.yaml")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"]
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=cfg["embedding_model"]
    )

    docs = []

    for path in Path(cfg["data"]["documents_dir"]).glob("*.txt"):
        loader = TextLoader(str(path), encoding="utf-8")
        for doc in loader.load():
            chunks = splitter.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": path.name,
                            "chunk_id": f"{path.stem}_{i}"
                        }
                    )
                )

    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=cfg["vectorstore_dir"]
    )

    print(f"✅ Indexed {len(docs)} chunks")


if __name__ == "__main__":
    ingest()
