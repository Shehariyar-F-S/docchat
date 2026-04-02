from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
from app.core.config import get_settings
from app.core.logging import logger
import tempfile, os

settings = get_settings()

# Load once at module level — not per request
_embedding_model = None

def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        logger.info("loading_embedding_model", model=settings.embedding_model)
        _embedding_model = SentenceTransformer(settings.embedding_model)
    return _embedding_model

def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()

def process_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Load PDF, chunk it, return list of chunk dicts with metadata."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ".", " "]
        )
        chunks = splitter.split_documents(pages)

        result = []
        for i, chunk in enumerate(chunks):
            result.append({
                "text": chunk.page_content,
                "metadata": {
                    "filename": filename,
                    "page": chunk.metadata.get("page", 0),
                    "chunk_index": i,
                    "source": filename
                }
            })

        logger.info("pdf_processed",
                    filename=filename,
                    pages=len(pages),
                    chunks=len(result))
        return result

    finally:
        os.unlink(tmp_path)