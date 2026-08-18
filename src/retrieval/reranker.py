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
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        max_length: int = 512,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._model: Optional[CrossEncoder] = None

    def _get_model(self) -> CrossEncoder:
        """Lazy load the CrossEncoder model."""
        if self._model is None:
            logger.info(f"⏳ Loading Cross-Encoder Model: [bold cyan]{self.model_name}[/bold cyan]...")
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
        pairs: List[Tuple[str, str]] = [(query, c.content) for c in candidates]

        # Execute scoring in async thread pool
        scores = await asyncio.to_thread(
            model.predict,
            pairs,
            batch_size=32,
            show_progress_bar=False,
        )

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
