from pathlib import Path
from tqdm import tqdm
from whoosh import index
from whoosh.fields import Schema, TEXT, ID
from whoosh.analysis import StemmingAnalyzer
import faiss
import numpy as np

from .utils import load_config, ensure_dir
from .embeddings import EmbeddingModel


def chunk_text(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def build_bm25_index(docs, index_dir):
    ensure_dir(index_dir)

    schema = Schema(
        doc_id=ID(stored=True),
        content=TEXT(stored=True, analyzer=StemmingAnalyzer())
    )

    if not index.exists_in(index_dir):
        ix = index.create_in(index_dir, schema)
    else:
        ix = index.open_dir(index_dir)

    writer = ix.writer()
    for doc_id, text in docs:
        writer.add_document(doc_id=str(doc_id), content=text)
    writer.commit()


def build_faiss_index(texts, model, index_dir):
    ensure_dir(index_dir)

    embeddings = model.encode(texts)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized vectors
    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, str(Path(index_dir) / "faiss.index"))
    np.save(Path(index_dir) / "texts.npy", np.array(texts, dtype=object))


def ingest():
    cfg = load_config("configs/retrieval_config.yaml")

    model = EmbeddingModel(cfg["embedding_model"])

    all_chunks = []
    doc_id = 0

    for file in tqdm(Path(cfg["data_dir"]).glob("*.txt"), desc="Reading docs"):
        text = file.read_text(encoding="utf-8")
        chunks = chunk_text(text, cfg["chunk_size"], cfg["chunk_overlap"])

        for chunk in chunks:
            all_chunks.append((doc_id, chunk))
            doc_id += 1

    print(f"Total chunks: {len(all_chunks)}")

    build_bm25_index(all_chunks, cfg["bm25_index_dir"])
    build_faiss_index([c[1] for c in all_chunks], model, cfg["faiss_index_dir"])

    print("✅ Hybrid indexes built successfully.")


if __name__ == "__main__":
    ingest()
