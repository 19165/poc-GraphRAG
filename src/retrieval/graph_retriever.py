import logging
import json
import ollama
from typing import List, Dict, Any

from src.graph.neo4j_client import Neo4jClient
from src.routing.router import CYPHER_TEMPLATES
from src.extraction.ollama_extractor import extract_json_from_text

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GraphRetriever:
    """
    [Task 3.3] Graph Routing Path
    ทำหน้าที่รับคำถามจากผู้ใช้ -> สกัดชื่อ Entity -> แปลงเป็น ID (Node Resolution) -> ค้นหาใน Graph Database
    """
    def __init__(self, model_name: str = "gemma4:cloud"):
        self.model_name = model_name
        self.client = ollama.Client()
        self.neo4j = Neo4jClient()

    def extract_entities_from_query(self, query: str) -> List[str]:
        """
        ใช้ LLM ดึงชื่อ Entity (Keyword สำคัญ) ออกมาจากคำถาม
        """
        prompt = f"""Extract the main entities (e.g. models, systems, concepts, paper names) from the question below.
Output ONLY a valid JSON array of strings. No markdown formatting, no explanations.

Example:
Question: What is the relationship between AutoGPT and GPT-4?
Output: ["AutoGPT", "GPT-4"]

Question: {query}
Output: """
        try:
            response = self.client.chat(model=self.model_name, messages=[
                {"role": "user", "content": prompt}
            ])
            raw_content = response['message']['content']
            
            # ใช้ Helper ที่เขียนไว้ตอน Phase 1 ดึง JSON ออกมา
            json_str = extract_json_from_text(raw_content)
            entities = json.loads(json_str)
            
            if isinstance(entities, list):
                return entities
            return []
        except Exception as e:
            logger.error(f"Failed to extract entities from query: {e}")
            return []

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        ดึงข้อมูลความสัมพันธ์ของ Entity ใน Graph
        """
        # 1. Extract Entities
        entities = self.extract_entities_from_query(query)
        logger.info(f"Extracted entities from query: {entities}")
        
        if not entities:
            return []

        results = []
        with self.neo4j.driver.session() as session:
            for raw_entity in entities:
                # 2. Resolve to Node ID (เช่น "Auto GPT" -> "autogpt")
                canonical_id = self.neo4j.resolve_entity(raw_entity)
                logger.info(f"Resolved '{raw_entity}' -> '{canonical_id}'")
                
                # 3. Run Parameterized Cypher (ป้องกัน Cypher Injection / Syntax Error)
                query_str = CYPHER_TEMPLATES["entity_neighborhood"]
                
                result = session.run(query_str, entity_name=canonical_id)
                for record in result:
                    results.append(record.data())
                    
        return results

    def get_parent_texts(self, leaf_ids: List[str]) -> List[Dict[str, Any]]:
        """
        นำ Leaf Chunk IDs ที่ได้จาก Vector Search มาค้นหา Parent Text ที่กว้างขึ้น
        จาก Neo4j โดยตามเส้นทาง (Parent)-[:CONTAINS*1..2]->(Leaf)
        """
        if not leaf_ids:
            return []
            
        results = []
        try:
            with self.neo4j.driver.session() as session:
                query = """
                UNWIND $leaf_ids AS leaf_id
                MATCH (parent:Chunk)-[:CONTAINS*1..2]->(leaf:Chunk {id: leaf_id})
                WHERE parent.level = 'middle' OR parent.level = 'root'
                RETURN leaf.id AS leaf_id, parent.text AS parent_text, parent.level AS parent_level
                """
                # เพื่อหลีกเลี่ยงผลลัพธ์ซ้ำซ้อน จะดึงแค่ middle หรือ root ก็ได้ แต่เอามาหมดก่อน
                result = session.run(query, leaf_ids=leaf_ids)
                
                for record in result:
                    results.append({
                        "leaf_id": record["leaf_id"],
                        "parent_text": record["parent_text"],
                        "parent_level": record["parent_level"]
                    })
        except Exception as e:
            logger.error(f"Error fetching parent texts from graph: {e}")
            
        return results

if __name__ == "__main__":
    retriever = GraphRetriever(model_name="gemma4:cloud")
    # ลองค้นหาคำถามที่มีอยู่ในเปเปอร์ที่เราโหลดไป (RAC)
    q = "What is RAC and what is it applied to?"
    res = retriever.retrieve(q)
    print(f"\nQuery: {q}")
    print(f"Results: {res}")
