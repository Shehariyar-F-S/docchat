import ollama
import time
from app.core.config import get_settings
from app.core.logging import logger

settings = get_settings()

RAG_PROMPT = """You are a precise document assistant. Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't have enough information to answer this."
Always cite which document and page your answer comes from.

Context:
{context}

Question: {question}

Answer:"""

def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        parts.append(
            f"[Source {i+1}: {meta['filename']}, page {meta['page']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)

def generate(question: str, chunks: list[dict]) -> tuple[str, float]:
    context = build_context(chunks)
    prompt = RAG_PROMPT.format(context=context, question=question)

    start = time.perf_counter()

    try:
        client = ollama.Client(host=settings.ollama_host)
        response = client.chat(
            model=settings.ollama_model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1}   # low temp = factual, less creative
        )
        answer = response["message"]["content"]
    except Exception as e:
        logger.error("generation_failed", error=str(e))
        answer = f"Generation failed: {str(e)}"

    elapsed_ms = (time.perf_counter() - start) * 1000

    logger.info("generation_complete",
                model=settings.ollama_model,
                elapsed_ms=round(elapsed_ms, 2))
    return answer, elapsed_ms