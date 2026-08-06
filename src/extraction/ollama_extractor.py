import re
import json
import logging
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field, ValidationError

from src.config.ontology import VALID_ENTITIES, VALID_RELATIONSHIPS, EntityType, RelationshipType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------
# 1. Pydantic Schemas สำหรับ Validation (Task 1.5)
# ------------------------------------------------------------------------

class Entity(BaseModel):
    name: str = Field(description="Canonical name of the entity")
    type: EntityType = Field(description="Type of the entity from the ontology")

class Relationship(BaseModel):
    source_entity: str = Field(description="Name of the source entity")
    target_entity: str = Field(description="Name of the target entity")
    relationship_type: RelationshipType = Field(description="Type of the relationship from the ontology")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0", ge=0.0, le=1.0)

class ExtractionResult(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]


# ------------------------------------------------------------------------
# 2. JSON Parser Helper (Task 1.4)
# ------------------------------------------------------------------------

def extract_json_from_text(text: str) -> str:
    """
    ฟังก์ชัน Helper สำหรับดึงเฉพาะก้อน JSON ออกมาจากคำตอบของ LLM 
    เพื่อแก้ปัญหา Ollama พ่นน้ำลาย (Chatter) ปนมากับ JSON
    """
    # มองหาเนื้อหาที่อยู่ระหว่าง ```json และ ```
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        return json_match.group(1)
    
    # ถ้าไม่มี Markdown code block ให้ลองหาปีกกาเปิดปิดที่เป็น Object นอกสุด
    json_match = re.search(r'\{.*\}', text, re.DOTALL)
    if json_match:
        return json_match.group(0)
        
    return text # คืนค่ากลับไปเผื่อมันเป็น JSON เพียวๆ อยู่แล้ว


# ------------------------------------------------------------------------
# 3. Ollama Extractor + Self-Correction Loop (Task 1.4 & 1.5)
# ------------------------------------------------------------------------

class OllamaExtractor:
    """
    คลาสสำหรับเรียกใช้งาน Ollama API เพื่อสกัด Entity และ Relationship
    พร้อมกลไก Self-Correction หาก LLM ตอบผิด Schema
    """
    def __init__(self, model_name: str = "gemma4:cloud"):
        self.model_name = model_name
        try:
            import ollama
            self.client = ollama.Client()
        except ImportError:
            logger.error("Please install ollama-python: uv add ollama")
            raise

    def get_extraction_prompt(self, text_chunk: str) -> str:
        """สร้าง Prompt ที่บังคับให้ LLM ตอบเป็น JSON ตาม Ontology ที่กำหนดแบบเป๊ะๆ"""
        return f"""You are a strict data extraction AI. Extract entities and relationships from the text below.
You MUST output ONLY a valid JSON object matching the strict schema below. No explanations.

Valid Entity Types: {', '.join(VALID_ENTITIES)}
Valid Relationship Types: {', '.join(VALID_RELATIONSHIPS)}

Schema:
{{
  "entities": [
    {{"name": "EntityName1", "type": "EntityTypeFromList"}}
  ],
  "relationships": [
    {{"source_entity": "EntityName1", "target_entity": "EntityName2", "relationship_type": "RelationshipTypeFromList", "confidence": 0.95}}
  ]
}}

Text to process:
{text_chunk}
"""

    def extract_with_retry(self, text_chunk: str, max_retries: int = 3) -> Optional[ExtractionResult]:
        """
        ส่งข้อความไปให้ Ollama สกัดข้อมูล หากผิด Schema จะส่ง Error กลับไปให้แก้ (Self-Correction)
        """
        prompt = self.get_extraction_prompt(text_chunk)
        messages = [{"role": "user", "content": prompt}]
        
        for attempt in range(max_retries):
            try:
                # เรียกใช้งาน Ollama 
                response = self.client.chat(model=self.model_name, messages=messages)
                raw_content = response['message']['content']
                
                # 1. สกัดเฉพาะ JSON ออกมาด้วย Helper Function
                json_str = extract_json_from_text(raw_content)
                
                # 2. ลอง Parse String เป็น JSON Dictionary
                parsed_dict = json.loads(json_str)
                
                # 3. Validate ด้วย Pydantic Schema
                result = ExtractionResult(**parsed_dict)
                logger.info(f"Extraction successful on attempt {attempt + 1}")
                return result
                
            except json.JSONDecodeError as e:
                error_msg = f"Failed to parse JSON. Error: {str(e)}. Please output ONLY valid JSON without any markdown or extra text."
                logger.warning(f"Attempt {attempt + 1} failed: JSON Decode Error.")
                
            except ValidationError as e:
                # ถ้าผิด Ontology หรือ Data Type ไม่ตรง ให้โยน Pydantic Error กลับไปให้มันอ่าน
                error_msg = f"JSON does not match schema. Errors:\n{e.json()}\nPlease correct these errors and ensure types match the allowed lists."
                logger.warning(f"Attempt {attempt + 1} failed: Schema Validation Error.")
                
            except Exception as e:
                error_msg = f"Unexpected error: {str(e)}"
                logger.warning(f"Attempt {attempt + 1} failed: {e}")

            # เพิ่ม Error เข้าไปใน Message History เพื่อให้มันเรียนรู้และแก้ไข (Self-Correction)
            messages.append({"role": "assistant", "content": raw_content if 'raw_content' in locals() else "{}"})
            messages.append({"role": "user", "content": error_msg})

        logger.error(f"Failed to extract data after {max_retries} attempts.")
        return None

if __name__ == "__main__":
    # Test Extraction
    extractor = OllamaExtractor(model_name="gemma4:cloud")
    sample_text = "AutoGPT uses GPT-4 for planning tasks, achieving a success rate of 85%."
    result = extractor.extract_with_retry(sample_text)
    if result:
        print("\n[Test Result] Extracted Entities:", [e.name for e in result.entities])
        print("[Test Result] Extracted Relationships:", [r.relationship_type.value for r in result.relationships])
