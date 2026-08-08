import logging
from typing import List, Dict, Any, Optional
from neo4j import GraphDatabase
import re

from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Neo4jClient:
    """
    คลาสสำหรับจัดการข้อมูลลง Neo4j (Graph Database)
    รวมถึงการทำ Entity Resolution (แก้ปัญหาชื่อ Entity ซ้ำซ้อน)
    และการเขียนข้อมูลด้วย idempotent MERGE (Task 1.6 & 1.7)
    """
    
    def __init__(self, uri: str = None, user: str = None, password: str = None):
        uri = uri or settings.neo4j_uri
        user = user or settings.neo4j_user
        password = password or settings.neo4j_password
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        
    def close(self):
        self.driver.close()

    def _normalize_name(self, name: str) -> str:
        """
        [Task 1.6] Entity Resolution: Normalization
        ปรับชื่อให้อยู่ในรูปแบบมาตรฐาน (ตัวเล็กทั้งหมด ลบช่องว่างและอักขระพิเศษ)
        เพื่อป้องกันปัญหาเช่น "AutoGPT", "Auto-GPT", "auto gpt" กลายเป็นคนละ Node
        """
        normalized = name.lower()
        normalized = re.sub(r'[^a-z0-9]', '', normalized)
        return normalized

    def resolve_entity(self, name: str, entity_type: str = "") -> str:
        """
        [Task 1.6] ตรวจสอบและแปลงชื่อ Entity เป็นชื่อ Canonical ที่ถูกต้อง
        * ปัจจุบันใช้ String Normalization เป็น Baseline
        * อนาคตสามารถเสียบ HuggingFace BAAI/BGE-M3 Embedding ตรงนี้เพื่อหาระยะ Similarity 
          ถ้าเกิน Threshold (เช่น 0.90) ให้มองว่าเป็น Entity เดียวกัน
        """
        return self._normalize_name(name)

    def _sanitize_relationship_type(self, rel_type: str) -> str:
        """Helper for checking and converting relationship types to cypher syntax"""
        rel_type_safe = re.sub(r'[^A-Z_]', '', rel_type)
        return rel_type_safe if rel_type_safe else "RELATED_TO"

    def ingest_entities_and_relationships(self, chunk_id: str, extraction_result: dict):
        """
        [Task 1.7] เขียนข้อมูลลง Neo4j โดยใช้คำสั่ง MERGE 
        เพื่อป้องกันข้อมูลซ้ำซ้อน (Idempotency) และแนบ chunk_id ไปกับทุกความสัมพันธ์ (Edge)
        """
        entities = extraction_result.get("entities", [])
        relationships = extraction_result.get("relationships", [])

        with self.driver.session() as session:
            # 1. เขียน Entity (Nodes)
            for ent in entities:
                raw_name = ent.get("name")
                canonical_name = self.resolve_entity(raw_name, ent.get("type", ""))
                
                # ใช้ MERGE สร้างหรืออัปเดต Node
                # เก็บ raw_name ไว้ใน alias list เผื่อไว้ใช้ค้นหา
                query = """
                MERGE (n:Entity {id: $canonical_name})
                ON CREATE SET n.name = $raw_name, n.type = $type, n.aliases = [$raw_name]
                ON MATCH SET n.aliases = CASE WHEN NOT $raw_name IN n.aliases THEN n.aliases + $raw_name ELSE n.aliases END
                """
                session.run(query, canonical_name=canonical_name, raw_name=raw_name, type=ent.get("type", "Unknown"))
                
            # 2. เขียน Relationship (Edges)
            for rel in relationships:
                source_canonical = self.resolve_entity(rel.get("source_entity"), "")
                target_canonical = self.resolve_entity(rel.get("target_entity"), "")
                rel_type = rel.get("relationship_type", "RELATED_TO").upper()
                
                # เช็คและแปลงชื่อประเภทความสัมพันธ์ให้ถูก syntax ของ cypher
                rel_type_safe = self._sanitize_relationship_type(rel_type)
                
                # สร้างความสัมพันธ์และแนบ chunk_id เพื่อใช้อ้างอิง (Citation) ใน Phase 4
                query = f"""
                MATCH (source:Entity {{id: $source}})
                MATCH (target:Entity {{id: $target}})
                MERGE (source)-[r:{rel_type_safe}]->(target)
                ON CREATE SET r.chunk_ids = [$chunk_id], r.confidence = $confidence
                ON MATCH SET r.chunk_ids = CASE WHEN NOT $chunk_id IN r.chunk_ids THEN r.chunk_ids + $chunk_id ELSE r.chunk_ids END
                """
                session.run(query, source=source_canonical, target=target_canonical, chunk_id=chunk_id, confidence=rel.get("confidence", 1.0))
                
        logger.info(f"Ingested {len(entities)} entities and {len(relationships)} relationships from chunk {chunk_id}.")

    def ingest_chunk_hierarchy(self, chunk_id: str, text: str, level: str, parent_ids: List[str]):
        """
        บันทึก Node แบบ Hierarchical Chunking ลง Neo4j
        พร้อมระบุระดับชั้น (level) และเชื่อมความสัมพันธ์ (CONTAINS) ไปยัง Parent
        """
        try:
            with self.driver.session() as session:
                # 1. บันทึก/อัปเดต Chunk Node ปัจจุบัน
                session.run(
                    """
                    MERGE (c:Chunk {id: $chunk_id})
                    SET c.text = $text, c.level = $level
                    """,
                    chunk_id=chunk_id, text=text, level=level
                )
                
                # 2. เชื่อมความสัมพันธ์กับ Parent Nodes
                for p_id in parent_ids:
                    session.run(
                        """
                        MERGE (p:Chunk {id: $parent_id})
                        MERGE (c:Chunk {id: $chunk_id})
                        MERGE (p)-[:CONTAINS]->(c)
                        """,
                        parent_id=p_id, chunk_id=chunk_id
                    )
        except Exception as e:
            logger.error(f"Error ingesting chunk hierarchy for {chunk_id}: {e}")

if __name__ == "__main__":
    # Test (ต้องรัน docker-compose up -d ก่อน)
    client = Neo4jClient()
    sample_data = {
        "entities": [
            {"name": "Auto-GPT", "type": "AgentArchitecture"},
            {"name": "GPT-4", "type": "LLM"}
        ],
        "relationships": [
            {"source_entity": "Auto-GPT", "target_entity": "GPT-4", "relationship_type": "USES_MODEL", "confidence": 0.95}
        ]
    }
    try:
        client.ingest_entities_and_relationships(chunk_id="test_chunk_001", extraction_result=sample_data)
        logger.info("Test ingestion successful.")
    except Exception as e:
        logger.error(f"Neo4j connection failed. Please ensure docker-compose up is running. Error: {e}")
    finally:
        client.close()
