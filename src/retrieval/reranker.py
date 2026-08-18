import asyncio
from typing import List, Tuple, Optional
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

from src.config.logger import logger


class RerankCandidate(BaseModel):
    """Candidate text passage to be re-ranked."""
    id: str
    content: str
    initial_score: float = 0.0
    metadata: dict = Field(default_factory=dict)


class RerankResult(BaseModel):
    """Re-ranked candidate with Cross-Encoder score."""
    id: str
    content: str
    rerank_score: float
    initial_score: float = 0.0
    rank: int
    metadata: dict = Field(default_factory=dict)


class CrossEncoderReranker:
    """
    High-precision Cross-Encoder Re-ranker using BAAI/bge-reranker-large.
    Runs locally on PyTorch to re-score candidate passages against the query.
    Includes in-memory scoring cache to avoid redundant cross-encoder computations.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        max_length: int = 512,
        device: Optional[str] = None,
        cache_size: int = 2048,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._model: Optional[CrossEncoder] = None
        self._cache: Dict[Tuple[str, str], float] = {}
        self.cache_size = cache_size

    def _get_model(self) -> CrossEncoder:
        """Loads the CrossEncoder model with local cache priority."""
        if self._model is None:
            logger.info(f"⏳ Loading Cross-Encoder Model: [bold cyan]{self.model_name}[/bold cyan]...")
            try:
                self._model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                self._model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                )
            logger.info(f"✅ Loaded Cross-Encoder [bold green]{self.model_name}[/bold green] successfully!")
        return self._model

    def preload(self):
        """Pre-warms and loads the cross-encoder model into memory at startup."""
        self._get_model()

    async def rerank(
        self,
        query: str,
        candidates: List[RerankCandidate],
        top_k: Optional[int] = None,
    ) -> List[RerankResult]:
        """
        Re-ranks a list of candidate passages for a given query.
        Returns candidates sorted in descending order of rerank_score.
        """
        if not candidates:
            return []

        model = self._get_model()
        pairs_to_predict: List[Tuple[str, str]] = []
        pair_indices: List[int] = []
        scores: List[float] = [0.0] * len(candidates)

        # Check cache first
        for idx, c in enumerate(candidates):
            pair_key = (query, c.content)
            if pair_key in self._cache:
                scores[idx] = self._cache[pair_key]
            else:
                pairs_to_predict.append(pair_key)
                pair_indices.append(idx)

        # Compute missing scores in thread pool
        if pairs_to_predict:
            predicted = await asyncio.to_thread(
                model.predict,
                pairs_to_predict,
                batch_size=32,
                show_progress_bar=False,
            )
            for idx, p_score in zip(pair_indices, predicted):
                scores[idx] = float(p_score)
                pair_key = (query, candidates[idx].content)
                if len(self._cache) < self.cache_size:
                    self._cache[pair_key] = float(p_score)

        scored_candidates: List[Tuple[RerankCandidate, float]] = list(zip(candidates, scores))
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        k = top_k or len(candidates)
        results: List[RerankResult] = []
        for rank_idx, (cand, score) in enumerate(scored_candidates[:k], start=1):
            results.append(
                RerankResult(
                    id=cand.id,
                    content=cand.content,
                    rerank_score=float(score),
                    initial_score=cand.initial_score,
                    rank=rank_idx,
                    metadata=cand.metadata,
                )
            )

        return results
