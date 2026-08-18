from typing import List, Dict, Any, Optional, Set
from pydantic import BaseModel, Field

from src.graph.neo4j_manager import Neo4jManager
from src.retrieval.cypher_templates import CYPHER_TEMPLATES
from src.config.logger import logger


class GraphFact(BaseModel):
    """Represents a single structured fact / edge retrieved from Neo4j."""
    source_entity: str
    source_type: Optional[str] = "Entity"
    relation_type: str
    target_entity: str
    target_type: Optional[str] = "Entity"
    source_chunk_id: Optional[str] = None
    description: Optional[str] = None
    confidence: float = 1.0


class GraphRetrievalResult(BaseModel):
    """Result container for Neo4j Graph traversal."""
    template_used: str
    facts: List[GraphFact] = Field(default_factory=list)
    source_chunk_ids: List[str] = Field(default_factory=list, description="Unique chunk IDs providing provenance")
    raw_records: List[Dict[str, Any]] = Field(default_factory=list)


class GraphRetriever:
    """
    Executes Parameterized Cypher Queries against Neo4j to retrieve structured
    subgraphs, entity dependencies, and provenance chunk links.
    """

    def __init__(self, neo4j_manager: Neo4jManager):
        self.neo4j = neo4j_manager

    async def retrieve_by_entities(
        self,
        entity_names: List[str],
        template_name: Optional[str] = None,
        limit: int = 25,
    ) -> GraphRetrievalResult:
        """
        Executes a parameterized Cypher template for given entity names.
        """
        if not entity_names:
            return GraphRetrievalResult(template_used="NONE", facts=[], source_chunk_ids=[])

        chosen_template = template_name or "ENTITY_SUBGRAPH_2HOP"
        if chosen_template not in CYPHER_TEMPLATES:
            chosen_template = "ENTITY_SUBGRAPH_2HOP"

        template_meta = CYPHER_TEMPLATES[chosen_template]
        cypher_query = template_meta["query"]

        # Normalize entity names to lowercase for robust matching
        normalized_names = [e.strip().lower() for e in entity_names if e.strip()]

        params: Dict[str, Any] = {
            "entity_names": normalized_names,
            "limit": limit,
        }

        # If comparison template, pass entity_1 and entity_2
        if chosen_template == "ENTITY_COMPARISON":
            params["entity_1"] = normalized_names[0] if len(normalized_names) > 0 else ""
            params["entity_2"] = normalized_names[1] if len(normalized_names) > 1 else ""

        await self.neo4j.connect()

        facts: List[GraphFact] = []
        chunk_ids: Set[str] = set()
        raw_records: List[Dict[str, Any]] = []

        try:
            async with self.neo4j.driver.session() as session:
                result = await session.run(cypher_query, **params)
                records = await result.data()
                raw_records = records

                for r in records:
                    if "source_entity" in r and "target_entity" in r:
                        chunk_id = r.get("source_chunk_id")
                        if chunk_id:
                            chunk_ids.add(chunk_id)

                        fact = GraphFact(
                            source_entity=r.get("source_entity", ""),
                            source_type=r.get("source_type") or "Entity",
                            relation_type=r.get("relation_type", "RELATED_TO"),
                            target_entity=r.get("target_entity", ""),
                            target_type=r.get("target_type") or "Entity",
                            source_chunk_id=chunk_id,
                            description=r.get("description"),
                            confidence=float(r.get("confidence", 1.0) or 1.0),
                        )
                        facts.append(fact)

                    elif "shared_neighbor" in r:
                        # Direct comparison record
                        e1 = r.get("entity_1", "")
                        e2 = r.get("entity_2", "")
                        shared = r.get("shared_neighbor")
                        if shared:
                            r1 = r.get("e1_relation_to_shared") or "RELATES_TO"
                            r2 = r.get("e2_relation_to_shared") or "RELATES_TO"
                            if r.get("e1_chunk_id"):
                                chunk_ids.add(r["e1_chunk_id"])
                            if r.get("e2_chunk_id"):
                                chunk_ids.add(r["e2_chunk_id"])

                            facts.append(GraphFact(source_entity=e1, relation_type=r1, target_entity=shared, source_chunk_id=r.get("e1_chunk_id")))
                            facts.append(GraphFact(source_entity=e2, relation_type=r2, target_entity=shared, source_chunk_id=r.get("e2_chunk_id")))

        except Exception as e:
            logger.error(f"❌ [GraphRetriever] Cypher execution error for template {chosen_template}: {e}")

        return GraphRetrievalResult(
            template_used=chosen_template,
            facts=facts,
            source_chunk_ids=sorted(list(chunk_ids)),
            raw_records=raw_records,
        )

    async def retrieve_chunk_grounded_entities(
        self, chunk_ids: List[str], limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Retrieves domain entities grounded to specific Chunk IDs."""
        if not chunk_ids:
            return []

        template = CYPHER_TEMPLATES["CHUNK_GROUNDED_ENTITIES"]["query"]
        await self.neo4j.connect()

        async with self.neo4j.driver.session() as session:
            result = await session.run(template, chunk_ids=chunk_ids, limit=limit)
            return await result.data()
