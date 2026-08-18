import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from src.vector.pgvector_manager import PgVectorManager
from src.vector.embedding_generator import EmbeddingGenerator
from src.config.logger import logger


class VectorChunkHit(BaseModel):
    """Represents a matched text chunk from pgvector."""
    chunk_id: str
    document_id: str
    chapter_title: str
    section_title: str
    page_number: int
    content: str
    cosine_similarity: float
    next_chunk_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VectorRetrievalResult(BaseModel):
    """Container for vector semantic search results."""
    query: str
    top_k: int
    hits: List[VectorChunkHit] = Field(default_factory=list)


class VectorRetriever:
    """
    Performs dense semantic vector search on pgvector (doco_chunks) using BAAI/bge-m3 embeddings.
    """

    def __init__(
        self,
        pgvector_manager: PgVectorManager,
        embedding_generator: EmbeddingGenerator,
    ):
        self.pgvector = pgvector_manager
        self.embedder = embedding_generator

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        ef_search: int = 100,
        filter_document_id: Optional[str] = None,
    ) -> VectorRetrievalResult:
        """
        Embeds the query text and retrieves top_k most similar document chunks.
        """
        clean_query = query.strip()
        if not clean_query:
            return VectorRetrievalResult(query=query, top_k=top_k, hits=[])

        try:
            # 1. Generate query embedding vector using Hugging Face BGE-M3
            query_embedding = await self.embedder.generate_embedding(clean_query)

            # 2. Query PostgreSQL pgvector with HNSW index
            raw_hits = await self.pgvector.vector_search(
                query_embedding=query_embedding,
                top_k=top_k,
                ef_search=ef_search,
                filter_document_id=filter_document_id,
            )

            hits: List[VectorChunkHit] = []
            for r in raw_hits:
                meta = r.get("metadata", {})
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = {}

                hit = VectorChunkHit(
                    chunk_id=r["id"],
                    document_id=r.get("document_id", "") or (meta.get("document_id", "") if meta else ""),
                    chapter_title=r.get("chapter_title", "") or "",
                    section_title=r.get("section_title", "") or "",
                    page_number=int(r.get("page_number", 1) or 1),
                    content=r.get("content", ""),
                    cosine_similarity=float(r.get("cosine_similarity", 0.0)),
                    next_chunk_id=r.get("next_chunk_id"),
                    metadata=meta if isinstance(meta, dict) else {},
                )
                hits.append(hit)

            return VectorRetrievalResult(
                query=clean_query,
                top_k=top_k,
                hits=hits,
            )

        except Exception as e:
            logger.error(f"❌ [VectorRetriever] Vector search failed: {e}")
            return VectorRetrievalResult(query=clean_query, top_k=top_k, hits=[])
