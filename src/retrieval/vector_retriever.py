import logging
from typing import List, Dict

from src.vector.pgvector_client import VectorClient

logger = logging.getLogger(__name__)

class VectorRetriever:
    """
    รับผิดชอบในการดึงข้อมูลจาก Vector Database
    (ทำหน้าที่เหมือนกับ GraphRetriever แต่ดึงจากอีกระบบ)
    """
    def __init__(self, vector_client: VectorClient = None):
        self.client = vector_client or VectorClient()
        
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, str]]:
        """
        รับคำถามแล้วคืนค่าลิสต์ของ Chunk ที่เกี่ยวข้อง
        """
        if not query:
            return []
            
        return self.client.search(query, top_k=top_k)
