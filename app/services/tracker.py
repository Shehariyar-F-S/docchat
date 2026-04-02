import mlflow
from app.core.config import get_settings
from app.core.logging import logger

settings = get_settings()

def setup_mlflow():
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment)
    logger.info("mlflow_configured", uri=settings.mlflow_tracking_uri)

def log_query(
    question: str,
    answer: str,
    chunks: list[dict],
    retrieval_ms: float,
    generation_ms: float,
    model: str
) -> str:
    """Log a single RAG query as an MLflow run. Returns run_id."""
    try:
        with mlflow.start_run() as run:
            # Parameters — what was configured
            mlflow.log_params({
                "model": model,
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "retrieval_k": settings.retrieval_k,
            })

            # Metrics — what happened
            mlflow.log_metrics({
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_ms": retrieval_ms + generation_ms,
                "chunks_retrieved": len(chunks),
                "avg_relevance_score": sum(
                    c["relevance_score"] for c in chunks
                ) / max(len(chunks), 1),
                "answer_length": len(answer),
            })

            # Tags — metadata for filtering in UI
            mlflow.set_tags({
                "question_preview": question[:100],
                "sources": ", ".join(
                    set(c["metadata"]["filename"] for c in chunks)
                )
            })

            return run.info.run_id

    except Exception as e:
        logger.warning("mlflow_logging_failed", error=str(e))
        return "unavailable"