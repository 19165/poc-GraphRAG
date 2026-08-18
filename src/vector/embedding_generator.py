import asyncio
from typing import List, Optional
from sentence_transformers import SentenceTransformer
from src.config.logger import logger


class EmbeddingGenerator:
    """
    Generates dense vector embeddings using local Hugging Face SentenceTransformers (BAAI/bge-m3).
    Runs purely locally on PyTorch without relying on Ollama.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    def _get_model(self) -> SentenceTransformer:
        """Lazy load the Hugging Face SentenceTransformer model."""
        if self._model is None:
            logger.info(f"⏳ Loading Hugging Face Embedding Model: [bold cyan]{self.model_name}[/bold cyan]...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"✅ Loaded [bold green]{self.model_name}[/bold green] successfully!")
        return self._model

    def preload(self):
        """Pre-warms and loads the embedding model into memory at startup."""
        self._get_model()

    async def generate_embedding(self, text: str) -> List[float]:
        """Generates a single dense embedding vector for a given text."""
        model = self._get_model()
        # Run blocking model inference in async thread pool
        embedding = await asyncio.to_thread(
            model.encode,
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    async def generate_embeddings_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        delay_seconds: Optional[float] = None,
        rate_limit_concurrency: Optional[int] = None,
    ) -> List[List[float]]:
        """
        Generates dense embeddings for a batch of text chunks using local SentenceTransformers.
        """
        if not texts:
            return []

        model = self._get_model()
        b_size = batch_size or self.batch_size

        embeddings = await asyncio.to_thread(
            model.encode,
            texts,
            batch_size=b_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()
