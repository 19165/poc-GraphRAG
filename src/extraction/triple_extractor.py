import re
import yaml
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
import ollama

from src.extraction.schema import (
    DoCoChunk,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionBatchResult,
)
from src.extraction.json_healer import parse_llm_json_to_pydantic
from src.config.logger import logger


class TripleExtractor:
    """
    TripleExtractor uses an LLM (via Ollama AsyncClient) to extract domain entities
    and relationships from textbook chunks. Constrained by ontology_schema.yaml.
    Supports asynchronous batch extraction with rate limiting, delay latency, and progress callbacks.
    """

    def __init__(
        self,
        model_name: str = "gemma4:cloud",
        ollama_host: str = "http://localhost:11434",
        ontology_path: Optional[Path] = None,
        rate_limit_concurrency: int = 5,
        batch_delay_seconds: float = 0.5,
    ):
        self.model_name = model_name
        self.ollama_host = ollama_host
        self.client = ollama.AsyncClient(host=self.ollama_host)
        self.rate_limit_concurrency = rate_limit_concurrency
        self.batch_delay_seconds = batch_delay_seconds

        project_root = Path(__file__).resolve().parent.parent.parent
        self.ontology_path = ontology_path or (project_root / "ontology_schema.yaml")
        self.ontology = self._load_ontology(self.ontology_path)

    def _load_ontology(self, path: Path) -> Dict[str, Any]:
        """Loads and parses the ontology YAML definition."""
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _build_system_prompt(self) -> str:
        """Constructs a strict system prompt embedding the ontology rules and JSON schema."""
        entity_types = self.ontology.get("entity_types", {})
        relationship_types = self.ontology.get("relationship_types", {})

        entity_desc_lines = []
        for name, meta in entity_types.items():
            desc = meta.get("description", "")
            entity_desc_lines.append(f"- **{name}**: {desc}")

        rel_desc_lines = []
        for name, meta in relationship_types.items():
            if name in ["HAS_CHAPTER", "HAS_SECTION", "CONTAINS_CHUNK", "NEXT_CHUNK", "MENTIONS"]:
                continue  # Skip structural links handled by parser
            desc = meta.get("description", "")
            source = meta.get("source_type", "Any")
            target = meta.get("target_type", "Any")
            rel_desc_lines.append(f"- **{name}** ({source} -> {target}): {desc}")

        prompt = f"""You are an expert Knowledge Graph Information Extraction system specializing in Academic and Technical Textbooks.
Your task is to extract domain entities and relationships from the provided text chunk strictly adhering to the ontology schema below.

### ALLOWED ENTITY TYPES:
{chr(10).join(entity_desc_lines)}

### ALLOWED RELATIONSHIP TYPES:
{chr(10).join(rel_desc_lines)}

### EXTRACTION RULES:
1. ONLY use the allowed Entity Types and Relationship Types listed above. Do not invent new types.
2. Canonicalize entity names (e.g. use 'Graph Neural Network' instead of 'GNNs' or 'graph neural networks', and provide 'GNN' in aliases if present).
3. Every extracted relation MUST have its source and target entities present in the entities list.
4. Output MUST strictly be valid JSON enclosed in ```json ... ``` matching this JSON schema:

```json
{{
  "chunk_id": "<provided_chunk_id>",
  "entities": [
    {{
      "name": "Graph Convolutional Network",
      "entity_type": "Model",
      "source_chunk_id": "<provided_chunk_id>",
      "properties": {{"aliases": ["GCN"], "year_proposed": 2017}},
      "confidence": 0.95
    }}
  ],
  "relations": [
    {{
      "source_entity": "Graph Convolutional Network",
      "source_type": "Model",
      "relation_type": "USES",
      "target_entity": "Graph Convolution",
      "target_type": "Concept",
      "source_chunk_id": "<provided_chunk_id>",
      "description": "GCN uses first-order localized spectral graph convolutions",
      "confidence": 0.95
    }}
  ]
}}
```"""
        return prompt

    async def extract_from_chunk(self, chunk: DoCoChunk) -> ExtractionBatchResult:
        """
        Extracts entities and relations from a single DoCoChunk using Ollama LLM.
        """
        system_prompt = self._build_system_prompt()
        user_prompt = f"""Chunk ID: {chunk.id}
Chapter: {chunk.chapter_title}
Section: {chunk.section_title} (Page {chunk.page_number})

Text Content:
\"\"\"
{chunk.content}
\"\"\"

Extract all entities and relationships from this text following the system instructions."""

        try:
            response = await self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": 0.1},
            )

            raw_text = response.get("message", {}).get("content", "")
            result = parse_llm_json_to_pydantic(raw_text, ExtractionBatchResult)

            if result:
                # Ensure chunk_id consistency
                result.chunk_id = chunk.id
                for entity in result.entities:
                    entity.source_chunk_id = chunk.id
                for relation in result.relations:
                    relation.source_chunk_id = chunk.id
                return result

        except Exception as e:
            logger.warning(f"⚠️ Extraction failed for chunk {chunk.id}: {e}")

        # Return empty batch if failed or no entities extracted
        return ExtractionBatchResult(chunk_id=chunk.id, entities=[], relations=[])

    async def extract_batch(
        self,
        chunks: List[DoCoChunk],
        rate_limit_concurrency: Optional[int] = None,
        delay_seconds: Optional[float] = None,
        on_chunk_completed: Optional[Callable[[DoCoChunk, ExtractionBatchResult], None]] = None,
    ) -> List[ExtractionBatchResult]:
        """
        Extracts entities and relations from a batch of chunks concurrently with rate limiting,
        delay latency, and real-time incremental completion callbacks.
        """
        concurrency = rate_limit_concurrency or self.rate_limit_concurrency
        delay = delay_seconds if delay_seconds is not None else self.batch_delay_seconds
        semaphore = asyncio.Semaphore(concurrency)

        async def _extract_worker(chunk: DoCoChunk, index: int):
            async with semaphore:
                if delay > 0 and index > 0:
                    await asyncio.sleep(delay)
                try:
                    res = await self.extract_from_chunk(chunk)
                except Exception as e:
                    logger.warning(f"⚠️ Exception during chunk extraction [{chunk.id}]: {e}")
                    res = ExtractionBatchResult(chunk_id=chunk.id, entities=[], relations=[])

                if on_chunk_completed:
                    try:
                        on_chunk_completed(chunk, res)
                    except Exception as cb_err:
                        logger.warning(f"⚠️ Callback error for {chunk.id}: {cb_err}")
                return res

        tasks = [_extract_worker(chunk, idx) for idx, chunk in enumerate(chunks)]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        return list(results)
