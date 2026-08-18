import asyncio
from typing import List, Dict, Any, Optional, Set, Tuple
from pydantic import BaseModel, Field

from src.routing.intent_router import IntentRouter
from src.routing.schema import QueryIntent, RoutingResult
from src.retrieval.graph_retriever import GraphRetriever, GraphFact, GraphRetrievalResult
from src.retrieval.vector_retriever import VectorRetriever, VectorChunkHit, VectorRetrievalResult
from src.retrieval.reranker import CrossEncoderReranker, RerankCandidate, RerankResult
from src.vector.pgvector_manager import PgVectorManager
from src.config.logger import logger


class RetrievalHyperparameters(BaseModel):
    """Configurable Hyperparameters for Hybrid Retrieval Optimization & Experiments."""
    ef_search: int = Field(default=100, description="HNSW dynamic candidate search list size (pgvector)")
    cosine_threshold: float = Field(default=0.45, ge=0.0, le=1.0, description="Minimum cosine similarity cutoff")
    top_k_candidates: int = Field(default=10, ge=1, le=50, description="Number of candidate chunks retrieved before re-ranking")
    final_top_k: int = Field(default=5, ge=1, le=20, description="Final number of top chunks delivered after re-ranking")
    expand_next_chunk: bool = Field(default=True, description="Whether to fetch sequential next chunk for context continuity")
    min_graph_confidence: float = Field(default=0.85, ge=0.0, le=1.0, description="Minimum graph edge confidence threshold")
    max_graph_facts: int = Field(default=25, ge=1, le=100, description="Maximum graph relationship triples to retrieve")
    enable_reranker: bool = Field(default=True, description="Whether to execute Cross-Encoder Re-ranking on candidates")
    rrf_k: int = Field(default=60, ge=1, description="Reciprocal Rank Fusion constant k")


class GroundedContextChunk(BaseModel):
    """A text chunk with provenance grounding and re-ranking scores."""
    chunk_id: str
    chapter_title: str
    section_title: str
    page_number: int
    content: str
    source: str = Field(description="'vector_search', 'graph_provenance', or 'adjacent_expansion'")
    similarity_score: Optional[float] = None
    rerank_score: Optional[float] = None
    next_chunk_id: Optional[str] = None


class HybridRetrievalContext(BaseModel):
    """Unified context object passed to Phase 4 Answer Synthesizer."""
    query: str
    routing: RoutingResult
    graph_facts: List[GraphFact] = Field(default_factory=list)
    chunks: List[GroundedContextChunk] = Field(default_factory=list)
    all_mentioned_entities: List[str] = Field(default_factory=list)
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)


class HybridRetriever:
    """
    Advanced Multi-Source Hybrid Retriever coordinating:
    1. LangChain LCEL Intent Router (GRAPH / VECTOR / HYBRID)
    2. Dynamic Neo4j Subgraph Traversal with Confidence Filtering
    3. HNSW Dense Vector Search on PostgreSQL pgvector (BGE-M3 1024-dim, dynamic ef_search)
    4. Shared Chunk ID Expansion + Adjacent Next Chunk Window Expansion
    5. Reciprocal Rank Fusion (RRF) & Cross-Encoder Re-ranking (BAAI/bge-reranker-large)
    """

    def __init__(
        self,
        router: IntentRouter,
        graph_retriever: GraphRetriever,
        vector_retriever: VectorRetriever,
        pgvector_manager: PgVectorManager,
        reranker: Optional[CrossEncoderReranker] = None,
        default_params: Optional[RetrievalHyperparameters] = None,
    ):
        self.router = router
        self.graph = graph_retriever
        self.vector = vector_retriever
        self.pgvector = pgvector_manager
        self.reranker = reranker or CrossEncoderReranker()
        self.default_params = default_params or RetrievalHyperparameters()

    async def retrieve(
        self,
        query: str,
        params: Optional[RetrievalHyperparameters] = None,
        filter_document_id: Optional[str] = None,
    ) -> HybridRetrievalContext:
        """
        Executes optimized multi-source retrieval pipeline with configurable hyperparameters.
        """
        cfg = params or self.default_params

        # Step 1: Query Intent Routing
        routing = await self.router.route_query(query)
        logger.info(
            f"🧭 Query Intent: [bold yellow]{routing.intent.value}[/bold yellow] "
            f"(Confidence: {routing.confidence:.2f}, Entities: {routing.focus_entities})"
        )

        if routing.intent == QueryIntent.OUT_OF_SCOPE:
            return HybridRetrievalContext(
                query=query,
                routing=routing,
                graph_facts=[],
                chunks=[],
                all_mentioned_entities=[],
                retrieval_metadata={"status": "out_of_scope"},
            )

        graph_facts: List[GraphFact] = []
        provenance_chunk_ids: Set[str] = set()
        assembled_chunks: Dict[str, GroundedContextChunk] = {}
        vector_ranks: Dict[str, int] = {}
        graph_ranks: Dict[str, int] = {}
        all_entities: Set[str] = set(routing.focus_entities)

        # Step 2 & 3: Parallel Execution of Neo4j Graph Traversal & pgvector Semantic Search
        async def fetch_graph() -> Optional[GraphRetrievalResult]:
            if routing.intent in [QueryIntent.GRAPH, QueryIntent.HYBRID] or routing.focus_entities:
                return await self.graph.retrieve_by_entities(
                    entity_names=routing.focus_entities,
                    template_name=routing.recommended_template,
                    limit=cfg.max_graph_facts,
                )
            return None

        async def fetch_vector() -> VectorRetrievalResult:
            return await self.vector.retrieve(
                query=query,
                top_k=cfg.top_k_candidates,
                ef_search=cfg.ef_search,
                filter_document_id=filter_document_id,
            )

        # Run both independent database engines simultaneously!
        graph_res, vector_res = await asyncio.gather(fetch_graph(), fetch_vector())

        # Process Graph Results
        if graph_res is not None:
            for f in graph_res.facts:
                if f.confidence >= cfg.min_graph_confidence:
                    graph_facts.append(f)
                    if f.source_chunk_id:
                        provenance_chunk_ids.add(f.source_chunk_id)
                    all_entities.add(f.source_entity)
                    all_entities.add(f.target_entity)

            # Record graph rank for RRF
            for idx, cid in enumerate(graph_res.source_chunk_ids, start=1):
                graph_ranks[cid] = idx

        # Process Vector Results
        for rank_idx, vh in enumerate(vector_res.hits, start=1):
            if vh.cosine_similarity >= cfg.cosine_threshold:
                assembled_chunks[vh.chunk_id] = GroundedContextChunk(
                    chunk_id=vh.chunk_id,
                    chapter_title=vh.chapter_title,
                    section_title=vh.section_title,
                    page_number=vh.page_number,
                    content=vh.content,
                    source="vector_search",
                    similarity_score=vh.cosine_similarity,
                    next_chunk_id=vh.next_chunk_id,
                )
                vector_ranks[vh.chunk_id] = rank_idx

        # Step 4: Shared Chunk ID Expansion (fetch text for graph provenance chunks)
        missing_chunk_ids = [cid for cid in provenance_chunk_ids if cid not in assembled_chunks]
        if missing_chunk_ids:
            await self.pgvector.connect()
            try:
                async with self.pgvector.pool.acquire() as conn:
                    rows = await conn.fetch(
                        """
                        SELECT id, chapter_title, section_title, page_number, content, next_chunk_id
                        FROM doco_chunks
                        WHERE id = ANY($1::text[]);
                        """,
                        missing_chunk_ids,
                    )
                    for r in rows:
                        cid = r["id"]
                        assembled_chunks[cid] = GroundedContextChunk(
                            chunk_id=cid,
                            chapter_title=r.get("chapter_title", "") or "",
                            section_title=r.get("section_title", "") or "",
                            page_number=int(r.get("page_number", 1) or 1),
                            content=r.get("content", ""),
                            source="graph_provenance",
                            similarity_score=None,
                            next_chunk_id=r.get("next_chunk_id"),
                        )
            except Exception as e:
                logger.warning(f"⚠️ Failed to expand graph chunk IDs: {e}")

        # Step 5: Adjacent Next Chunk Window Expansion (if enabled)
        if cfg.expand_next_chunk:
            next_ids = [
                c.next_chunk_id for c in list(assembled_chunks.values())
                if c.next_chunk_id and c.next_chunk_id not in assembled_chunks
            ][:5]  # Limit to top 5 adjacent expansions
            if next_ids:
                try:
                    async with self.pgvector.pool.acquire() as conn:
                        next_rows = await conn.fetch(
                            "SELECT id, chapter_title, section_title, page_number, content, next_chunk_id FROM doco_chunks WHERE id = ANY($1::text[]);",
                            next_ids,
                        )
                        for nr in next_rows:
                            assembled_chunks[nr["id"]] = GroundedContextChunk(
                                chunk_id=nr["id"],
                                chapter_title=nr.get("chapter_title", "") or "",
                                section_title=nr.get("section_title", "") or "",
                                page_number=int(nr.get("page_number", 1) or 1),
                                content=nr.get("content", ""),
                                source="adjacent_expansion",
                                similarity_score=None,
                                next_chunk_id=nr.get("next_chunk_id"),
                            )
                except Exception as e:
                    logger.warning(f"⚠️ Adjacent chunk expansion failed: {e}")

        # Step 6: Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        all_candidate_ids = set(assembled_chunks.keys())
        k = cfg.rrf_k

        for cid in all_candidate_ids:
            score = 0.0
            if cid in vector_ranks:
                score += 1.0 / (k + vector_ranks[cid])
            if cid in graph_ranks:
                score += 1.0 / (k + graph_ranks[cid])
            rrf_scores[cid] = score

        candidate_list = list(assembled_chunks.values())

        # Step 7: Cross-Encoder Re-ranking (if enabled)
        final_chunks: List[GroundedContextChunk] = []

        if cfg.enable_reranker and candidate_list:
            rerank_cands = [
                RerankCandidate(
                    id=c.chunk_id,
                    content=f"{c.chapter_title} - {c.section_title}: {c.content}",
                    initial_score=rrf_scores.get(c.chunk_id, 0.0),
                )
                for c in candidate_list
            ]
            rerank_results = await self.reranker.rerank(
                query=query,
                candidates=rerank_cands,
                top_k=cfg.final_top_k,
            )

            for rr in rerank_results:
                orig = assembled_chunks[rr.id]
                orig.rerank_score = rr.rerank_score
                final_chunks.append(orig)
        else:
            # Sort by RRF score descending
            candidate_list.sort(key=lambda c: rrf_scores.get(c.chunk_id, 0.0), reverse=True)
            final_chunks = candidate_list[:cfg.final_top_k]

        return HybridRetrievalContext(
            query=query,
            routing=routing,
            graph_facts=graph_facts,
            chunks=final_chunks,
            all_mentioned_entities=sorted(list(all_entities)),
            retrieval_metadata={
                "ef_search": cfg.ef_search,
                "cosine_threshold": cfg.cosine_threshold,
                "total_candidates": len(candidate_list),
                "final_count": len(final_chunks),
                "reranker_enabled": cfg.enable_reranker,
            },
        )
