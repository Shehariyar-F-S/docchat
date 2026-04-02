from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging, logger
from app.services.embedder import get_embedding_model
from app.services.tracker import setup_mlflow

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    setup_logging()
    logger.info("starting_docchat", env=settings.app_env)

    # Pre-load embedding model (slow first time, fast after)
    get_embedding_model()

    # Configure MLflow
    setup_mlflow()

    logger.info("docchat_ready")
    yield

    # Shutdown
    logger.info("shutting_down")

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,   # hide docs in production
    redoc_url=None
)

app.include_router(router, prefix="/api/v1")

@app.get("/")
def root():
    return {"service": settings.app_name, "status": "running"}