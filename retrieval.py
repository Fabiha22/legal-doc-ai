import uuid
import hashlib
from typing import Optional
import chromadb

from config import CHROMA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RETRIEVAL
from models import ExtractedDocument, RetrievedChunk


def _simple_embedding(texts: list[str]) -> list[list[float]]:
    """
    Offline embedding using character frequency vectors.
    No download needed — works without internet.
    """
    embeddings = []
    for text in texts:
        vec = [0.0] * 128
        text_lower = text.lower()
        for char in text_lower:
            idx = ord(char) % 128
            vec[idx] += 1.0
        # Normalize
        total = sum(vec) or 1.0
        vec = [v / total for v in vec]
        embeddings.append(vec)
    return embeddings


class SimpleEmbeddingFunction:
    def __call__(self, input: list[str]) -> list[list[float]]:
        return _simple_embedding(input)

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return _simple_embedding(input)

    def name(self) -> str:
        return "simple_embedding"


_ef = SimpleEmbeddingFunction()
_client = chromadb.PersistentClient(path=CHROMA_DIR)
_collection = _client.get_or_create_collection(
    name="legal_docs",
    embedding_function=_ef,
    metadata={"hnsw:space": "cosine"},
)


def chunk_text(text: str, doc_id: str) -> list[dict]:
    chunks = []
    start = 0
    chunk_index = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "id": f"{doc_id}_chunk_{chunk_index}",
                "text": chunk,
                "doc_id": doc_id,
                "chunk_index": chunk_index,
            })
        start += CHUNK_SIZE - CHUNK_OVERLAP
        chunk_index += 1
    return chunks


def index_document(doc: ExtractedDocument) -> int:
    chunks = chunk_text(doc.raw_text, doc.doc_id)
    if not chunks:
        return 0

    _collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{
            "doc_id": c["doc_id"],
            "chunk_index": c["chunk_index"],
            "filename": doc.filename,
            "doc_type": doc.structured_fields.get("document_type", "unknown"),
        } for c in chunks],
    )
    print(f"[retrieval] Indexed {len(chunks)} chunks for doc {doc.doc_id}")
    return len(chunks)


def retrieve(query: str, doc_ids: Optional[list[str]] = None, top_k: int = TOP_K_RETRIEVAL) -> list[RetrievedChunk]:
    where = {"doc_id": {"$in": doc_ids}} if doc_ids else None

    total = _collection.count()
    if total == 0:
        return []

    results = _collection.query(
        query_texts=[query],
        n_results=min(top_k, total),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    distances = results["distances"][0] if results["distances"] else []

    for text, meta, dist in zip(docs, metas, distances):
        score = round(1 / (1 + dist), 4)
        chunks.append(RetrievedChunk(
            chunk_id=str(uuid.uuid4())[:8],
            doc_id=meta.get("doc_id", ""),
            text=text,
            page_num=None,
            score=score,
        ))

    return chunks