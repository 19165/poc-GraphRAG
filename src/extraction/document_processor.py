import os
import hashlib
import json
import logging
from typing import List, Dict, Any
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import HierarchicalNodeParser
from llama_index.core.schema import TextNode, NodeRelationship

from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """
    รับผิดชอบในการอ่านไฟล์ PDF จากโฟลเดอร์ data/ และนำมาหั่นเป็น Chunk เล็กๆ (Document Chunking)
    พร้อมทั้งสร้างระบบ Caching เพื่อป้องกันการประมวลผลเอกสารเดิมซ้ำซ้อน (Budgeting/Caching mechanism)
    เพื่อประหยัด Cost ในการยิง LLM Extraction และหลีกเลี่ยงความซ้ำซ้อนในฐานข้อมูล
    """
    
    def __init__(self, data_dir: str = None, cache_file: str = None):
        self.data_dir = data_dir or settings.data_dir
        self.cache_file = cache_file or settings.processed_cache_file
        
        # ใช้ HierarchicalNodeParser ในการตัดแบ่งเป็นลำดับชั้น
        self.node_parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=settings.hierarchical_chunk_sizes,
            chunk_overlap=settings.chunk_overlap
        )
        self.processed_hashes = self._load_cache()

    def _load_cache(self) -> set:
        """
        โหลด Cache ประวัติการประมวลผลจากไฟล์ JSON 
        เพื่อตรวจสอบว่าไฟล์ PDF ตัวไหนเคยทำ Chunking และส่งเข้า Database ไปแล้ว
        """
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return set(data.get("processed_hashes", []))
            except Exception as e:
                logger.error(f"Error loading cache: {e}")
        return set()

    def _save_cache(self):
        """
        บันทึก Hash ของไฟล์ที่ประมวลผลสำเร็จแล้วลงไฟล์ JSON 
        เพื่อให้การรันรอบหน้า ระบบจะข้ามเอกสารเหล่านี้ไปเลย
        """
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump({"processed_hashes": list(self.processed_hashes)}, f, indent=4)

    def _get_file_hash(self, filepath: str) -> str:
        """
        สร้าง MD5 Hash จากเนื้อหาของไฟล์ทั้งหมด 
        เพื่อใช้เป็น Unique ID สำหรับตรวจสอบความเปลี่ยนแปลงหรือความซ้ำซ้อนของไฟล์เอกสาร
        """
        hasher = hashlib.md5()
        with open(filepath, "rb") as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()

    def process_documents(self) -> List[TextNode]:
        """
        Workflow หลักของ DocumentProcessor:
        1. โหลดเอกสารทั้งหมดจาก data_dir
        2. เช็คว่าไฟล์ไหนยังไม่เคยประมวลผล (คำนวณผ่าน Hash)
        3. หั่นเอกสารใหม่ที่เจอเป็น TextNode (Chunk) 
        4. สร้าง Unique ID ให้กับแต่ละ Chunk (ID นี้จะทำหน้าที่เป็น Shared Key ระหว่าง Graph และ Vector DB)
        5. อัปเดต Cache
        """
        if not os.path.exists(self.data_dir):
            logger.warning(f"Data directory {self.data_dir} does not exist.")
            return []

        # โหลดเอกสารเฉพาะไฟล์ .pdf ด้วย SimpleDirectoryReader
        reader = SimpleDirectoryReader(input_dir=self.data_dir, required_exts=[".pdf"])
        documents = reader.load_data()
        
        all_nodes: List[TextNode] = []
        new_hashes = set()
        
        # จัดกลุ่มเอกสารตามไฟล์ (LlamaIndex อาจแยก 1 ไฟล์เป็นหลายๆ Document object ตามหน้า)
        file_to_docs = {}
        for doc in documents:
            filename = doc.metadata.get("file_name")
            if filename not in file_to_docs:
                file_to_docs[filename] = []
            file_to_docs[filename].append(doc)

        # ประมวลผลทีละไฟล์
        for filename, docs in file_to_docs.items():
            self._process_single_document_group(filename, docs, all_nodes, new_hashes)
            
        return all_nodes
            
    def _process_single_document_group(self, filename: str, docs: List[Any], all_nodes: List[TextNode], new_hashes: set):
        """แยกการประมวลผลแต่ละไฟล์ออกมาเพื่อ SRP"""
        filepath = docs[0].metadata.get("file_path")
        file_hash = self._get_file_hash(filepath)
        
        # [Caching Mechanism] ตรวจสอบว่าไฟล์นี้เคยถูกหั่นและนำไปใช้งานแล้วหรือยัง
        if file_hash in self.processed_hashes:
            logger.info(f"Skipping {filename}: already processed (Hash: {file_hash})")
            return
            
        logger.info(f"Processing new file: {filename}")
        
        # หั่นเอกสารออกเป็น Chunk ย่อยๆ แบบ Hierarchical
        nodes = self.node_parser.get_nodes_from_documents(docs)
        
        # ปรับ Chunk ID ให้สัมพันธ์กับ file_hash เพื่อความสอดคล้องกันข้ามรัน 
        for node in nodes:
            # Llama-index generate node.node_id ให้อัตโนมัติ เราจะ append file_hash ข้างหน้า
            # เพื่อให้มั่นใจว่า uniqueness ต่อไฟล์
            original_id = node.node_id
            node.id_ = f"{file_hash}_{original_id}"
            
            # เก็บระดับชั้นเพื่อความสะดวก
            is_leaf = NodeRelationship.CHILD not in node.relationships
            is_root = NodeRelationship.PARENT not in node.relationships
            
            node.metadata["file_hash"] = file_hash
            if is_leaf:
                node.metadata["level"] = "leaf"
            elif is_root:
                node.metadata["level"] = "root"
            else:
                node.metadata["level"] = "middle"
                
            all_nodes.append(node)
            
        new_hashes.add(file_hash)
            
        # ถ้ามีไฟล์ใหม่ประมวลผลเสร็จ ให้บันทึกสถานะลง Cache ทันที
        if new_hashes:
            self.processed_hashes.update(new_hashes)
            self._save_cache()
            logger.info(f"Generated {len(all_nodes)} new chunks from {len(new_hashes)} files.")
        else:
            logger.info("No new files to process.")
            
        return all_nodes

if __name__ == "__main__":
    # ทดสอบรันการประมวลผลไฟล์ในโฟลเดอร์ data/
    processor = DocumentProcessor()
    nodes = processor.process_documents()
    if nodes:
        print(f"\n[Test Result] Sample Chunk ID: {nodes[0].id_}")
        # ใช้ encode/decode เพื่อป้องกัน Error เวลารันบน Windows Console (cp1252) ที่ไม่รองรับอักขระพิเศษบางตัว
        safe_text = nodes[0].text[:150].encode('utf-8', 'replace').decode('utf-8', 'replace')
        print(f"[Test Result] Sample Text: {safe_text}...")
