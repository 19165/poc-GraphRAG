import logging
import re
from typing import List, Dict, Any, Set
import ollama

from src.config import settings

logger = logging.getLogger(__name__)

class AnswerBuilder:
    """
    รับผิดชอบนำบริบท (Context) ที่ได้จาก Graph และ Vector มารวมกัน
    จากนั้นใช้ LLM ในการตอบคำถาม พร้อมการจัดการ Citation ที่เข้มงวด
    """
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.default_llm_model
        self.client = ollama.Client()

    def _build_graph_context_string(self, graph_results: List[Dict[str, Any]], valid_chunk_ids: Set[str]) -> str:
        """แปลง Graph Paths ให้อยู่ในรูปประโยคที่มนุษย์ (หรือ LLM) อ่านเข้าใจง่าย"""
        if not graph_results:
            return "No relationship data found."
        
        lines = []
        for r in graph_results:
            source = r.get('source', 'Unknown')
            rel = r.get('relationship', 'RELATED_TO')
            target = r.get('target', 'Unknown')
            chunk_ids = r.get('chunk_ids', [])
            
            # บันทึก chunk_id ไว้สำหรับ Validate citation
            for cid in chunk_ids:
                if cid:
                    valid_chunk_ids.add(cid)
                    
            citations = ", ".join(f"[{cid}]" for cid in chunk_ids if cid)
            lines.append(f"- {source} {rel} {target} (Sources: {citations})")
        return "\n".join(lines)

    def _build_vector_context_string(self, vector_results: List[Dict[str, Any]], valid_chunk_ids: Set[str]) -> str:
        """เตรียมข้อมูลจาก Vector โดยเน้นให้ LLM เห็น Chunk ID ชัดเจน"""
        if not vector_results:
            return "No detailed passages found."
        
        lines = []
        for r in vector_results:
            chunk_id = r.get('chunk_id')
            text = r.get('text', '')
            if chunk_id:
                valid_chunk_ids.add(chunk_id)
                # จัดรูปแบบให้อ่านง่าย
                clean_text = text.replace('\n', ' ').strip()
                lines.append(f"[{chunk_id}] {clean_text}")
        return "\n".join(lines)
        
    def _build_parent_context_string(self, parent_results: List[Dict[str, Any]], valid_chunk_ids: Set[str]) -> str:
        """เตรียมข้อมูลจาก Parent Nodes ที่เป็นบริบทที่กว้างกว่า Leaf"""
        if not parent_results:
            return ""
            
        lines = []
        for r in parent_results:
            leaf_id = r.get('leaf_id')
            parent_text = r.get('parent_text', '')
            level = r.get('parent_level', 'parent')
            
            # อนุญาตให้อ้างอิงถึง leaf_id ได้แม้มาจาก parent context
            if leaf_id:
                valid_chunk_ids.add(leaf_id)
                clean_text = parent_text.replace('\n', ' ').strip()
                lines.append(f"[{leaf_id}] ({level} context): {clean_text}")
        return "\n".join(lines)

    def _verify_citations(self, answer: str, valid_chunk_ids: Set[str]) -> str:
        """
        [Task 4.3] Strict Citation Verification
        ลบ Chunk ID มั่ว (Hallucinated) ที่ LLM สร้างขึ้นเองแต่มันไม่มีอยู่ใน Context
        """
        # ค้นหาข้อความในวงเล็บก้ามปู เช่น [test_chunk_001]
        tags = re.findall(r'\[(.*?)\]', answer)
        for tag in set(tags):
            if tag not in valid_chunk_ids:
                logger.warning(f"Removing hallucinated citation: [{tag}]")
                answer = answer.replace(f"[{tag}]", "")
        return answer

    def build_answer(self, query: str, graph_results: List[Dict], vector_results: List[Dict], parent_results: List[Dict] = None) -> str:
        valid_chunk_ids = set()
        
        graph_ctx = self._build_graph_context_string(graph_results, valid_chunk_ids)
        vector_ctx = self._build_vector_context_string(vector_results, valid_chunk_ids)
        parent_ctx = self._build_parent_context_string(parent_results or [], valid_chunk_ids)
        
        prompt = f"""You are a highly analytical and grounded AI assistant. 
Answer the user's question using ONLY the provided contexts.

CRITICAL RULE:
You MUST cite your sources. After every claim or sentence you make, append the exact `[chunk_id]` from the context that supports it.
Example: "AutoGPT uses GPT-4 [chunk_123]."
If the contexts do not contain the answer, reply with exactly: "I do not have enough information to answer this question."

=== Graph Context (Relationships) ===
{graph_ctx}

=== Vector Context (Detailed Passages) ===
{vector_ctx}

=== Broader Context (Parent Chunks) ===
{parent_ctx}

Question: {query}
Answer:"""

        try:
            response = self.client.chat(model=self.model_name, messages=[
                {"role": "system", "content": "You are a grounded RAG assistant. You strictly use provided context and always include [chunk_id] citations."},
                {"role": "user", "content": prompt}
            ])
            raw_answer = response['message']['content']
            
            # ตรวจสอบความถูกต้องของ Citation 
            verified_answer = self._verify_citations(raw_answer, valid_chunk_ids)
            return verified_answer
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            return "An error occurred while generating the answer."
