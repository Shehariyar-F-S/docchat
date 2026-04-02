import chromadb
from chromadb.config import Settings as ChromaSettings
from app.core.config import get_settings
from app.core.logging import logger
from app.services.embedder import embed_texts
import time

settings = get_settings()

_client = None

def get_chroma_client():
    global _client
    if _client is None:
        _client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        logger.info("chroma_connected",
                    host=settings.chroma_host,
                    port=settings.chroma_port)
    return _client

def get_or_create_collection(name: str):
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}   # cosine similarity for text
    )

def ingest_chunks(chunks: list[dict], collection_name: str) -> int:
    collection = get_or_create_collection(collection_name)

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    ids = [f"{c['metadata']['filename']}_{c['metadata']['chunk_index']}"
           for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas
    )
    logger.info("chunks_ingested", count=len(chunks), collection=collection_name)
    return len(chunks)

def retrieve(question: str, collection_name: str, k: int) -> tuple[list[dict], float]:
    start = time.perf_counter()

    collection = get_or_create_collection(collection_name)
    query_embedding = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    elapsed_ms = (time.perf_counter() - start) * 1000

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "metadata": meta,
            "relevance_score": round(1 - dist, 4)   # cosine: 1=identical
        })

    logger.info("retrieval_complete",
                question=question[:50],
                k=k,
                elapsed_ms=round(elapsed_ms, 2))
    return chunks, elapsed_ms