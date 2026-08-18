from typing import List, Dict, Any, Optional
from neo4j import AsyncGraphDatabase, AsyncDriver

from src.extraction.schema import (
    DoCoDocument,
    DoCoChapter,
    DoCoSection,
    DoCoChunk,
    ExtractedEntity,
    ExtractedRelation,
)
from src.config.logger import logger


class Neo4jManager:
    """
    Manages Neo4j Knowledge Graph operations using AsyncGraphDatabase driver.
    Supports DoCo structural hierarchy, Domain Knowledge Graph ingestion,
    and Citation/Provenance tracking via source_chunk_id.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "graphrag_secret_password",
    ):
        self.uri = uri
        self.user = user
        self.password = password
        self.driver: Optional[AsyncDriver] = None

    async def connect(self):
        """Initializes the async driver connection."""
        if not self.driver:
            self.driver = AsyncGraphDatabase.driver(
                self.uri, auth=(self.user, self.password)
            )

    async def close(self):
        """Closes the async driver connection."""
        if self.driver:
            await self.driver.close()
            self.driver = None

    async def init_schema_constraints(self):
        """Creates unique constraints and indexes for high query performance."""
        await self.connect()
        queries = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chapter) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Section) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (k:Chunk) REQUIRE k.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
            "CREATE INDEX IF NOT EXISTS FOR (e:Entity) ON (e.type)",
        ]
        async with self.driver.session() as session:
            for q in queries:
                try:
                    await session.run(q)
                except Exception as e:
                    logger.warning(f"⚠️ [Neo4jManager] Schema constraint warning: {e}")

    async def ingest_doco_document(self, doc: DoCoDocument):
        """
        Ingests the hierarchical DoCo Document tree into Neo4j:
        (:Document) -> [:HAS_CHAPTER] -> (:Chapter) -> [:HAS_SECTION] -> (:Section) -> [:CONTAINS_CHUNK] -> (:Chunk)
        and sequential [:NEXT_CHUNK] links between chunks.
        """
        await self.connect()
        async with self.driver.session() as session:
            # 1. Merge Document Node
            await session.run(
                """
                MERGE (d:Document {id: $doc_id})
                SET d.title = $title, d.author = $author, d.year = $year
                """,
                doc_id=doc.id,
                title=doc.title,
                author=doc.author,
                year=doc.year,
            )

            # 2. Ingest Chapters & Sections & Chunks
            for chap in doc.chapters:
                await session.run(
                    """
                    MATCH (d:Document {id: $doc_id})
                    MERGE (c:Chapter {id: $chap_id})
                    SET c.title = $title, c.chapter_number = $num, c.document_id = $doc_id
                    MERGE (d)-[:HAS_CHAPTER]->(c)
                    """,
                    doc_id=doc.id,
                    chap_id=chap.id,
                    title=chap.title,
                    num=chap.chapter_number,
                )

                for sec in chap.sections:
                    await session.run(
                        """
                        MATCH (c:Chapter {id: $chap_id})
                        MERGE (s:Section {id: $sec_id})
                        SET s.title = $title, s.section_number = $num, s.level = $level, s.chapter_id = $chap_id
                        MERGE (c)-[:HAS_SECTION]->(s)
                        """,
                        chap_id=chap.id,
                        sec_id=sec.id,
                        title=sec.title,
                        num=sec.section_number,
                        level=sec.level,
                    )

                    for chunk in sec.chunks:
                        await session.run(
                            """
                            MATCH (s:Section {id: $sec_id})
                            MERGE (k:Chunk {id: $chunk_id})
                            SET k.document_id = $doc_id,
                                k.chapter_id = $chap_id,
                                k.section_id = $sec_id,
                                k.page_number = $page,
                                k.token_count = $tokens,
                                k.content = $content,
                                k.content_hash = $hash
                            MERGE (s)-[:CONTAINS_CHUNK]->(k)
                            """,
                            sec_id=sec.id,
                            chunk_id=chunk.id,
                            doc_id=doc.id,
                            chap_id=chap.id,
                            page=chunk.page_number,
                            tokens=chunk.token_count,
                            content=chunk.content,
                            hash=chunk.content_hash,
                        )

            # 3. Link sequential NEXT_CHUNK edges
            all_chunks = doc.get_all_chunks()
            for chunk in all_chunks:
                if chunk.next_chunk_id:
                    await session.run(
                        """
                        MATCH (k1:Chunk {id: $curr_id})
                        MATCH (k2:Chunk {id: $next_id})
                        MERGE (k1)-[:NEXT_CHUNK]->(k2)
                        """,
                        curr_id=chunk.id,
                        next_id=chunk.next_chunk_id,
                    )

    async def ingest_resolved_knowledge(
        self,
        entities: List[ExtractedEntity],
        relations: List[ExtractedRelation],
    ):
        """
        Ingests resolved Domain Entities & Relationships into Neo4j.
        Creates (:Chunk)-[:MENTIONS]->(:Entity) and dynamic domain relations
        with source_chunk_id citation properties.
        """
        await self.connect()
        async with self.driver.session() as session:
            # 1. Ingest Entities & MENTIONS edges
            for ent in entities:
                aliases = ent.properties.get("aliases", [])
                await session.run(
                    f"""
                    MERGE (e:Entity {{name: $name}})
                    SET e:{ent.entity_type},
                        e.type = $type,
                        e.aliases = $aliases,
                        e.confidence = $confidence
                    WITH e
                    MATCH (k:Chunk {{id: $chunk_id}})
                    MERGE (k)-[:MENTIONS]->(e)
                    """,
                    name=ent.name,
                    type=ent.entity_type,
                    aliases=aliases,
                    confidence=ent.confidence,
                    chunk_id=ent.source_chunk_id,
                )

            # 2. Ingest Domain Relationships with provenance source_chunk_id
            for rel in relations:
                # Sanitize relation type for Cypher label
                rel_type = rel.relation_type.upper().replace(" ", "_")
                await session.run(
                    f"""
                    MATCH (s:Entity {{name: $source_name}})
                    MATCH (t:Entity {{name: $target_name}})
                    MERGE (s)-[r:{rel_type}]->(t)
                    SET r.source_chunk_id = $chunk_id,
                        r.description = $desc,
                        r.confidence = $conf
                    """,
                    source_name=rel.source_entity,
                    target_name=rel.target_entity,
                    chunk_id=rel.source_chunk_id,
                    desc=rel.description or "",
                    conf=rel.confidence,
                )
