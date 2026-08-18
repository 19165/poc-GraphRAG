import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from src.extraction.schema import (
    DoCoDocument,
    ExtractionBatchResult,
    ExtractedEntity,
    ExtractedRelation,
)
from src.config.logger import logger


class CacheManager:
    """
    Manages disk caching for each phase of the Ingestion Pipeline.
    Supports atomic and incremental caching to minimize LLM/LlamaParse costs.
    """

    def __init__(self, cache_dir: Optional[Path] = None):
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = (
                Path(__file__).resolve().parent.parent.parent / "data" / "cache"
            )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Document Parsing Cache
    def get_parsed_document_path(self, doc_id: str) -> Path:
        return self.cache_dir / f"parsed_{doc_id}.json"

    def load_parsed_document(self, doc_id: str) -> Optional[DoCoDocument]:
        cache_file = self.get_parsed_document_path(doc_id)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                doc = DoCoDocument.model_validate(data)
                logger.info(f"✨ [green]Loaded parsed document from cache:[/green] {cache_file.name}")
                return doc
            except Exception as e:
                logger.warning(f"⚠️ Failed to load parsed document cache: {e}")
        return None

    def save_parsed_document(self, doc: DoCoDocument) -> None:
        cache_file = self.get_parsed_document_path(doc.id)
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(doc.model_dump(), f, ensure_ascii=False, indent=2)
            logger.info(f"💾 [cyan]Cached parsed document to:[/cyan] {cache_file.name}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to save parsed document cache: {e}")

    # 2. Triple Extraction Cache (Incremental per Chunk ID)
    def get_extraction_cache_path(self, doc_id: str) -> Path:
        return self.cache_dir / f"extractions_{doc_id}.json"

    def load_extraction_cache(self, doc_id: str) -> Dict[str, ExtractionBatchResult]:
        cache_file = self.get_extraction_cache_path(doc_id)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                results: Dict[str, ExtractionBatchResult] = {}
                for chunk_id, res_data in data.items():
                    results[chunk_id] = ExtractionBatchResult.model_validate(res_data)
                logger.info(
                    f"✨ [green]Loaded {len(results)} cached chunk extractions from:[/green] {cache_file.name}"
                )
                return results
            except Exception as e:
                logger.warning(f"⚠️ Failed to load extraction cache: {e}")
        return {}

    def save_single_extraction(
        self,
        doc_id: str,
        chunk_id: str,
        result: ExtractionBatchResult,
        existing_cache: Dict[str, ExtractionBatchResult],
    ) -> None:
        """Incrementally saves a single chunk extraction result."""
        existing_cache[chunk_id] = result
        cache_file = self.get_extraction_cache_path(doc_id)
        try:
            serialized = {cid: res.model_dump() for cid, res in existing_cache.items()}
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(serialized, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"⚠️ Failed to incrementally save extraction cache: {e}")

    def save_all_extractions(
        self, doc_id: str, cache_dict: Dict[str, ExtractionBatchResult]
    ) -> None:
        cache_file = self.get_extraction_cache_path(doc_id)
        try:
            serialized = {cid: res.model_dump() for cid, res in cache_dict.items()}
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(serialized, f, ensure_ascii=False, indent=2)
            logger.info(f"💾 [cyan]Cached all {len(cache_dict)} chunk extractions to:[/cyan] {cache_file.name}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to save all extractions cache: {e}")

    # 3. Canonical Mapping & Entity Resolution Cache
    def get_canonical_cache_path(self, doc_id: str) -> Path:
        return self.cache_dir / f"canonical_map_{doc_id}.json"

    def load_canonical_cache(
        self, doc_id: str
    ) -> Optional[Tuple[Dict[str, str], Dict[str, List[str]]]]:
        cache_file = self.get_canonical_cache_path(doc_id)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                canonical_map = data.get("canonical_map", {})
                alias_registry = data.get("alias_registry", {})
                logger.info(f"✨ [green]Loaded canonical entity mapping from cache:[/green] {cache_file.name}")
                return canonical_map, alias_registry
            except Exception as e:
                logger.warning(f"⚠️ Failed to load canonical cache: {e}")
        return None

    def save_canonical_cache(
        self,
        doc_id: str,
        canonical_map: Dict[str, str],
        alias_registry: Dict[str, List[str]],
    ) -> None:
        cache_file = self.get_canonical_cache_path(doc_id)
        try:
            data = {
                "canonical_map": canonical_map,
                "alias_registry": alias_registry,
            }
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            logger.info(f"💾 [cyan]Cached canonical mapping to:[/cyan] {cache_file.name}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to save canonical cache: {e}")

    # 4. Embeddings Cache
    def get_embeddings_cache_path(self, doc_id: str) -> Path:
        return self.cache_dir / f"embeddings_{doc_id}.json"

    def load_embeddings_cache(self, doc_id: str) -> Dict[str, List[float]]:
        cache_file = self.get_embeddings_cache_path(doc_id)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                logger.info(f"✨ [green]Loaded {len(data)} cached embeddings from:[/green] {cache_file.name}")
                return data
            except Exception as e:
                logger.warning(f"⚠️ Failed to load embeddings cache: {e}")
        return {}

    def save_embeddings_cache(
        self, doc_id: str, embeddings_dict: Dict[str, List[float]]
    ) -> None:
        cache_file = self.get_embeddings_cache_path(doc_id)
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(embeddings_dict, f, ensure_ascii=False)
            logger.info(f"💾 [cyan]Cached {len(embeddings_dict)} embeddings to:[/cyan] {cache_file.name}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to save embeddings cache: {e}")
