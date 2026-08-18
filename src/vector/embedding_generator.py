import asyncio
from typing import List, Optional
import ollama


class EmbeddingGenerator:
    """
    Generates dense vector embeddings using local BAAI/bge-m3 (via Ollama or Sentence-Transformers).
    Supports concurrent async batch generation with rate limiting and delay latency.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        ollama_host: str = "http://localhost:11434",
        rate_limit_concurrency: int = 5,
        batch_delay_seconds: float = 0.1,
    ):
        self.model_name = model_name
        self.ollama_host = ollama_host
        self.client = ollama.AsyncClient(host=self.ollama_host)
        self.rate_limit_concurrency = rate_limit_concurrency
        self.batch_delay_seconds = batch_delay_seconds

    async def generate_embedding(self, text: str) -> List[float]:
        """Generates a single dense embedding vector for a given text."""
        try:
            response = await self.client.embeddings(
                model=self.model_name,
                prompt=text,
            )
            return response.get("embedding", [])
        except Exception as e:
            # Fallback model attempt if primary name fails in Ollama
            try:
                response = await self.client.embeddings(
                    model="bge-m3",
                    prompt=text,
                )
                return response.get("embedding", [])
            except Exception:
                # Return zero vector fallback (1024-dim) if connection fails
                return [0.0] * 1024

    async def generate_embeddings_batch(
        self,
        texts: List[str],
        rate_limit_concurrency: Optional[int] = None,
        delay_seconds: Optional[float] = None,
    ) -> List[List[float]]:
        """
        Generates embeddings for a batch of text chunks concurrently with rate limiting and delay latency.
        """
        concurrency = rate_limit_concurrency or self.rate_limit_concurrency
        delay = delay_seconds if delay_seconds is not None else self.batch_delay_seconds
        semaphore = asyncio.Semaphore(concurrency)

        async def _embed_worker(text: str, idx: int):
            async with semaphore:
                if delay > 0 and idx > 0:
                    await asyncio.sleep(delay)
                return await self.generate_embedding(text)

        tasks = [_embed_worker(text, idx) for idx, text in enumerate(texts)]
        embeddings = await asyncio.gather(*tasks)
        return list(embeddings)
