from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # App
    app_name: str = "DocChat RAG API"
    app_env: str = "development"
    debug: bool = False

    # ChromaDB
    chroma_host: str = "chromadb"
    chroma_port: int = 8001
    chroma_collection: str = "documents"

    # Ollama (LLM)
    ollama_host: str = "http://ollama:11434"
    ollama_model: str = "llama3.2:3b"        # small model, runs on CPU

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"  # fast, good quality, 80MB
    chunk_size: int = 512
    chunk_overlap: int = 64
    retrieval_k: int = 4                        # number of chunks to retrieve

    # MLflow
    mlflow_tracking_uri: str = "http://mlflow:5000"
    mlflow_experiment: str = "docchat-rag"

    # MinIO / S3
    minio_endpoint: str = "http://minio:9000"
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: str = "minioadmin"
    mlflow_artifact_bucket: str = "mlflow-artifacts"

    class Config:
        env_file = ".env"
        case_sensitive = False

@lru_cache()
def get_settings() -> Settings:
    return Settings()