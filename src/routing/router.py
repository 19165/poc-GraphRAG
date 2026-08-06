import time
import logging
from enum import Enum
import ollama

from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------
# 1. Routing Enums (Task 3.1)
# ------------------------------------------------------------------------
class RouteType(str, Enum):
    GRAPH = "Graph"
    VECTOR = "Vector"
    BOTH = "Both"

# ------------------------------------------------------------------------
# 2. Logging Decorator (Task 3.3)
# ------------------------------------------------------------------------
def track_latency(func):
    """
    [Task 3.3] Logging decorator เพื่อจับเวลาการทำงานของ Router
    และแจ้งเตือนหากใช้เวลาประมวลผลนานเกิน 300ms
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        latency_ms = (time.time() - start_time) * 1000
        
        if latency_ms > settings.latency_warning_threshold_ms:
            logger.warning(f"[\u26a0\ufe0f Slow Routing] {func.__name__} took {latency_ms:.2f} ms (> {settings.latency_warning_threshold_ms}ms)")
        else:
            logger.info(f"[\u23f1\ufe0f Fast Routing] {func.__name__} took {latency_ms:.2f} ms")
            
        return result
    return wrapper

# ------------------------------------------------------------------------
# 3. Cypher Template Library (Task 3.2)
# ------------------------------------------------------------------------
# [Task 3.2] เก็บ Template เอาไว้แทนการให้ LLM พ่นโค้ด Cypher ออกมาตรงๆ
# เป็นการบังคับให้ระบบมีความปลอดภัยและหลีกเลี่ยง Syntax Error ใน Cypher
CYPHER_TEMPLATES = {
    "entity_neighborhood": """
        MATCH (e:Entity {id: $entity_name})-[r]->(neighbor:Entity)
        RETURN e.id AS source, type(r) AS relationship, neighbor.id AS target, r.chunk_ids AS chunk_ids
        LIMIT 50
    """,
    "entity_concept": """
        MATCH (e:Entity {id: $entity_name})
        RETURN e.id AS entity, e.type AS type
    """
}

# ------------------------------------------------------------------------
# 4. Router (Task 3.1)
# ------------------------------------------------------------------------
class QueryRouter:
    """
    ใช้ โมเดลขนาดเล็ก (เช่น gemma4:cloud) พร้อม Few-shot prompt
    เพื่อให้ตัดสินใจเลือกเส้นทางค้นหาข้อมูลได้แม่นยำและกิน Resource น้อย
    """
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.default_llm_model
        self.client = ollama.Client()

    @track_latency
    def route_query(self, query: str) -> RouteType:
        """
        [Task 3.1] ให้ LLM วิเคราะห์คำถามและตัดสินใจเลือกว่าจะใช้ระบบไหน
        - Graph: คำถามเกี่ยวกับความสัมพันธ์
        - Vector: คำถามเกี่ยวกับกลไก, เหตุผล, เนื้อหาเชิงลึก
        - Both: ครอบคลุมทั้งสองด้าน (หรือเป็น Fallback)
        """
        prompt = f"""You are a fast, lightweight query router for a RAG system.
Given the user's question, route it to the appropriate database.

Rules:
- If the question is about relationships between entities (e.g. "Who authored...", "What is connected to...", "How does A relate to B"), return "Graph".
- If the question is about concepts, how things work, or detailed explanations (e.g. "Explain how X works...", "What are the limitations of Y"), return "Vector".
- If the question spans both relationships and deep conceptual knowledge, or you are unsure, return "Both".

Output ONLY the exact word: Graph, Vector, or Both. Do not add any punctuation or extra text.

Question: {query}
"""
        try:
            response = self.client.chat(model=self.model_name, messages=[
                {"role": "system", "content": "You are a strict output routing system."},
                {"role": "user", "content": prompt}
            ])
            answer = response['message']['content'].strip()
            
            # ตรวจสอบค่าผลลัพธ์ว่าตรงกับ Enum หรือไม่
            for r in RouteType:
                if r.value.lower() in answer.lower():
                    return r
                    
            logger.warning(f"Unrecognized routing output: '{answer}'. Falling back to 'Both'.")
            return RouteType.BOTH
            
        except Exception as e:
            logger.error(f"Routing failed due to error: {e}. Falling back to 'Both'.")
            return RouteType.BOTH

if __name__ == "__main__":
    # Test Router
    router = QueryRouter(model_name="gemma4:cloud")
    
    q1 = "Who is the author of RAC and what other papers did they write?"
    print(f"\nQuery: '{q1}'")
    print(f"Route: {router.route_query(q1).value}")
    
    q2 = "Explain the detailed mechanism of Activation Compression in LLMs."
    print(f"\nQuery: '{q2}'")
    print(f"Route: {router.route_query(q2).value}")
