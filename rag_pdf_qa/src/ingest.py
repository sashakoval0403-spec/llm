import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from generation.utils import load_config, ensure_dir


def ingest():
    cfg = load_config("configs/rag_config.yaml")
    pdf_dir = Path(cfg["pdf_dir"])
    vectorstore_dir = Path(cfg["vectorstore_dir"])
    ensure_dir(vectorstore_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"]
    )
    embeddings = HuggingFaceEmbeddings(
        model_name=cfg["embedding_model"]
    )
    documents: list[Document] = []

    for pdf_path in tqdm(list(pdf_dir.glob("*.pdf")), desc="Loading PDFs"):
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            chunks = splitter.split_text(page.page_content)
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": pdf_path.name,
                        "page": page.metadata.get("page", None),
                        "chunk_id": f"{pdf_path.stem}_p{page.metadata.get('page')}_{i}"
                    }
                )
                documents.append(doc)
    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(vectorstore_dir)
    )
    print(f"✅ Indexed {len(documents)} chunks")


if __name__ == "__main__":
    ingest()
