from typing import List, Dict, Any, Optional, Set
from pydantic import BaseModel, Field

from src.routing.intent_router import IntentRouter
from src.routing.schema import QueryIntent, RoutingResult
from src.retrieval.graph_retriever import GraphRetriever, GraphFact, GraphRetrievalResult
from src.retrieval.vector_retriever import VectorRetriever, VectorChunkHit, VectorRetrievalResult
from src.vector.pgvector_manager import PgVectorManager
from src.config.logger import logger


class GroundedContextChunk(BaseModel):
    """A text chunk with provenance grounding for generation."""
    chunk_id: str
    chapter_title: str
    section_title: str
    page_number: int
    content: str
    source: str = Field(description="'vector_search' or 'graph_provenance'")
    similarity_score: Optional[float] = None
    next_chunk_id: Optional[str] = None


class HybridRetrievalContext(BaseModel):
    """Unified context object passed to Phase 4 Answer Synthesizer."""
    query: str
    routing: RoutingResult
    graph_facts: List[GraphFact] = Field(default_factory=list)
    chunks: List[GroundedContextChunk] = Field(default_factory=list)
    all_mentioned_entities: List[str] = Field(default_factory=list)


class HybridRetriever:
    """
    Multi-Source Hybrid Retriever coordinating Intent Routing, Neo4j Graph Traversal,
    and PostgreSQL pgvector dense search via Shared Chunk ID expansion.
    """

    def __init__(
        self,
        router: IntentRouter,
        graph_retriever: GraphRetriever,
        vector_retriever: VectorRetriever,
        pgvector_manager: PgVectorManager,
    ):
        self.router = router
        self.graph = graph_retriever
        self.vector = vector_retriever
        self.pgvector = pgvector_manager

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        max_graph_facts: int = 20,
        filter_document_id: Optional[str] = None,
    ) -> HybridRetrievalContext:
        """
        Main retrieval orchestration pipeline:
        1. Classifies query intent and extracts focus entities.
        2. Routes to Graph, Vector, or Hybrid retrieval.
        3. Bridges Knowledge Graph edges and Vector text via Shared Chunk IDs.
        """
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
            )

        graph_facts: List[GraphFact] = []
        provenance_chunk_ids: Set[str] = set()
        assembled_chunks: Dict[str, GroundedContextChunk] = {}
        all_entities: Set[str] = set(routing.focus_entities)

        # Step 2: Graph Retrieval (for GRAPH or HYBRID intents, or when focus entities detected)
        if routing.intent in [QueryIntent.GRAPH, QueryIntent.HYBRID] or routing.focus_entities:
            graph_res = await self.graph.retrieve_by_entities(
                entity_names=routing.focus_entities,
                template_name=routing.recommended_template,
                limit=max_graph_facts,
            )
            graph_facts = graph_res.facts
            for cid in graph_res.source_chunk_ids:
                provenance_chunk_ids.add(cid)

            for f in graph_facts:
                all_entities.add(f.source_entity)
                all_entities.add(f.target_entity)

        # Step 3: Vector Semantic Retrieval (always enrich with semantic chunks)
        vector_res = await self.vector.retrieve(
            query=query,
            top_k=top_k,
            filter_document_id=filter_document_id,
        )
        for vh in vector_res.hits:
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

        # Step 4: Shared Chunk ID Expansion (fetch text for graph provenance chunk IDs)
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

        # Step 5: Entity Enrichment from Chunks
        chunk_id_list = list(assembled_chunks.keys())[:10]
        if chunk_id_list:
            grounded_nodes = await self.graph.retrieve_chunk_grounded_entities(chunk_id_list, limit=30)
            for gn in grounded_nodes:
                ename = gn.get("entity_name")
                if ename:
                    all_entities.add(ename)

        return HybridRetrievalContext(
            query=query,
            routing=routing,
            graph_facts=graph_facts,
            chunks=list(assembled_chunks.values()),
            all_mentioned_entities=sorted(list(all_entities)),
        )
