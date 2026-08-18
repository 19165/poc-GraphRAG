import asyncio
from typing import List, Optional
from typing import List, Optional, Dict
from sentence_transformers import SentenceTransformer
from src.config.logger import logger


class EmbeddingGenerator:
    """
    Generates dense embeddings using Hugging Face SentenceTransformer ('BAAI/bge-m3').
    Includes in-memory LRU embedding cache to eliminate duplicate model inferences.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        cache_size: int = 1024,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: Optional[SentenceTransformer] = None
        self._cache: Dict[str, List[float]] = {}
        self.cache_size = cache_size

    def _get_model(self) -> SentenceTransformer:
        """Loads SentenceTransformer with local offline cache priority."""
        if self._model is None:
            logger.info(f"⏳ Loading Hugging Face Embedding Model: [bold cyan]{self.model_name}[/bold cyan]...")
            try:
                # Try loading from local cache first
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                # Fallback to standard loading if not yet in cache
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )
            logger.info(f"✅ Loaded [bold green]{self.model_name}[/bold green] successfully!")
        return self._model

    def preload(self):
        """Pre-warms and loads the embedding model into memory at startup."""
        self._get_model()

    async def generate_embedding(self, text: str) -> List[float]:
        """Generates a dense embedding vector with in-memory caching."""
        clean_text = text.strip()
        if not clean_text:
            return [0.0] * 1024

        # Check in-memory cache
        if clean_text in self._cache:
            return self._cache[clean_text]

        model = self._get_model()
        embedding = await asyncio.to_thread(
            model.encode,
            clean_text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_list = embedding.tolist()

        # Cache result
        if len(self._cache) < self.cache_size:
            self._cache[clean_text] = emb_list

        return emb_list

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
