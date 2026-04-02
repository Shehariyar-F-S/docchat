from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from app.api.schemas import (
    IngestResponse, QueryRequest, QueryResponse,
    HealthResponse, Source
)
from app.services.embedder import process_pdf
from app.services.retriever import ingest_chunks, retrieve
from app.services.generator import generate
from app.services.tracker import log_query
from app.core.config import get_settings
from app.core.logging import logger
import httpx

router = APIRouter()
settings = get_settings()

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    collection: str = None
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    collection_name = collection or settings.chroma_collection
    file_bytes = await file.read()

    if len(file_bytes) > 50 * 1024 * 1024:   # 50MB limit
        raise HTTPException(413, "File too large (max 50MB)")

    try:
        chunks = process_pdf(file_bytes, file.filename)
        count = ingest_chunks(chunks, collection_name)
    except Exception as e:
        logger.error("ingest_failed", filename=file.filename, error=str(e))
        raise HTTPException(500, f"Ingestion failed: {str(e)}")

    return IngestResponse(
        status="success",
        filename=file.filename,
        chunks_created=count,
        collection=collection_name
    )


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    collection_name = request.collection or settings.chroma_collection
    k = request.k or settings.retrieval_k

    try:
        # Step 1: Retrieve relevant chunks
        chunks, retrieval_ms = retrieve(request.question, collection_name, k)

        if not chunks:
            raise HTTPException(404, "No documents found. Ingest some PDFs first.")

        # Step 2: Generate answer
        answer, generation_ms = generate(request.question, chunks)

        # Step 3: Log to MLflow (non-blocking — don't fail request if tracking fails)
        run_id = log_query(
            question=request.question,
            answer=answer,
            chunks=chunks,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            model=settings.ollama_model
        )

        sources = [
            Source(
                filename=c["metadata"]["filename"],
                page=c["metadata"]["page"],
                chunk_index=c["metadata"]["chunk_index"],
                relevance_score=c["relevance_score"]
            )
            for c in chunks
        ]

        return QueryResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            model=settings.ollama_model,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            mlflow_run_id=run_id
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("query_failed", error=str(e))
        raise HTTPException(500, f"Query failed: {str(e)}")


@router.get("/health", response_model=HealthResponse)
async def health():
    services = {}

    # Check ChromaDB
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(
                f"http://{settings.chroma_host}:{settings.chroma_port}/api/v1/heartbeat"
            )
            services["chromadb"] = "healthy" if r.status_code == 200 else "degraded"
    except:
        services["chromadb"] = "unreachable"

    # Check Ollama
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{settings.ollama_host}/api/tags")
            services["ollama"] = "healthy" if r.status_code == 200 else "degraded"
    except:
        services["ollama"] = "unreachable"

    # Check MLflow
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"{settings.mlflow_tracking_uri}/health")
            services["mlflow"] = "healthy" if r.status_code == 200 else "degraded"
    except:
        services["mlflow"] = "unreachable"

    overall = "healthy" if all(
        v == "healthy" for v in services.values()
    ) else "degraded"

    return HealthResponse(status=overall, services=services)