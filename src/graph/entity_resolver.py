import re
import asyncio
from typing import List, Dict, Set, Tuple, Optional
import ollama

from src.extraction.schema import ExtractedEntity, ExtractedRelation
from src.extraction.json_healer import extract_and_heal_json
from src.config.logger import logger


class EntityResolver:
    """
    Handles Entity Resolution & Deduplication for extracted Knowledge Graph entities.
    Uses Lexical Normalization + LLM Batch Deduplication to resolve synonyms,
    acronyms, and variations into canonical entity nodes with alias arrays.
    Supports asynchronous concurrency rate limiting and delay latency between batch LLM requests.
    """

    def __init__(
        self,
        model_name: str = "gemma4:cloud",
        ollama_host: str = "http://localhost:11434",
        rate_limit_concurrency: int = 5,
        batch_delay_seconds: float = 0.5,
    ):
        self.model_name = model_name
        self.ollama_host = ollama_host
        self.client = ollama.AsyncClient(host=self.ollama_host)
        self.rate_limit_concurrency = rate_limit_concurrency
        self.batch_delay_seconds = batch_delay_seconds

    def normalize_name(self, name: str) -> str:
        """Applies deterministic string normalization."""
        cleaned = name.strip()
        # Remove surrounding quotes or backticks
        cleaned = re.sub(r"^[\"\'`]+|[\"\'`]+$", "", cleaned)
        # Normalize whitespace
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    def _cluster_candidates_lexically(
        self, entities: List[ExtractedEntity]
    ) -> Dict[str, List[str]]:
        """
        Groups entities by entity_type and detects lexical clusters
        (e.g., words with same prefixes, acronyms, or casing differences).
        """
        by_type: Dict[str, Set[str]] = {}
        for ent in entities:
            norm_name = self.normalize_name(ent.name)
            if ent.entity_type not in by_type:
                by_type[ent.entity_type] = set()
            by_type[ent.entity_type].add(norm_name)

        return {k: sorted(list(v)) for k, v in by_type.items() if len(v) > 1}

    async def build_canonical_mapping(
        self,
        entities: List[ExtractedEntity],
        rate_limit_concurrency: Optional[int] = None,
        delay_seconds: Optional[float] = None,
    ) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
        """
        Builds a canonical mapping dictionary {raw_name: canonical_name}
        and alias registry {canonical_name: [aliases]} with rate limiting and delay latency.
        """
        concurrency = rate_limit_concurrency or self.rate_limit_concurrency
        delay = delay_seconds if delay_seconds is not None else self.batch_delay_seconds
        semaphore = asyncio.Semaphore(concurrency)

        clusters_by_type = self._cluster_candidates_lexically(entities)
        canonical_map: Dict[str, str] = {}
        alias_registry: Dict[str, List[str]] = {}

        # Default self-mapping
        for ent in entities:
            norm = self.normalize_name(ent.name)
            canonical_map[ent.name] = norm
            canonical_map[norm] = norm

        # If no clusters to resolve, return standard lexical mapping
        if not clusters_by_type:
            return canonical_map, alias_registry

        cluster_items = [(e_type, names) for e_type, names in clusters_by_type.items() if len(names) > 1]

        async def _resolve_cluster_worker(e_type: str, names: List[str], idx: int):
            async with semaphore:
                if delay > 0 and idx > 0:
                    await asyncio.sleep(delay)

                system_prompt = f"""You are an expert Ontology Entity Resolution system for Technical Textbooks.
Given a list of extracted entity names belonging to the '{e_type}' type, group duplicate or synonymous terms, acronyms, plural forms, and variations into a single CANONICAL entity name.

Rules:
1. Choose the full, most formal, standard technical term as the canonical name (e.g., 'Graph Neural Network' instead of 'GNN' or 'GNNs').
2. Return a JSON object with:
   - "canonical_mappings": {{ "variant_name": "Canonical Name" }}
   - "aliases": {{ "Canonical Name": ["variant1", "variant2", "acronym"] }}
3. Output MUST be valid JSON enclosed in ```json ... ```."""

                user_prompt = f"Entity Type: {e_type}\nEntity Names to resolve:\n" + "\n".join([f"- {n}" for n in names])

                try:
                    response = await self.client.chat(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        options={"temperature": 0.0},
                    )
                    raw_text = response.get("message", {}).get("content", "")
                    parsed = extract_and_heal_json(raw_text)
                    return e_type, parsed
                except Exception as e:
                    logger.warning(f"⚠️ [EntityResolver] LLM resolution failed for {e_type}: {e}. Keeping lexical names.")
                    return e_type, None

        tasks = [_resolve_cluster_worker(e_type, names, idx) for idx, (e_type, names) in enumerate(cluster_items)]
        results = await asyncio.gather(*tasks)

        for e_type, parsed in results:
            if parsed and "canonical_mappings" in parsed:
                for raw, canon in parsed["canonical_mappings"].items():
                    canon_clean = self.normalize_name(canon)
                    canonical_map[raw] = canon_clean
                    canonical_map[self.normalize_name(raw)] = canon_clean

            if parsed and "aliases" in parsed:
                for canon, alias_list in parsed["aliases"].items():
                    canon_clean = self.normalize_name(canon)
                    if canon_clean not in alias_registry:
                        alias_registry[canon_clean] = []
                    for a in alias_list:
                        if a not in alias_registry[canon_clean] and a != canon_clean:
                            alias_registry[canon_clean].append(a)

        return canonical_map, alias_registry

    def resolve_batch(
        self,
        entities: List[ExtractedEntity],
        relations: List[ExtractedRelation],
        canonical_map: Dict[str, str],
        alias_registry: Dict[str, List[str]],
    ) -> Tuple[List[ExtractedEntity], List[ExtractedRelation]]:
        """
        Rewrites entities and relations to use canonical names, merging duplicate entities.
        """
        resolved_entities_dict: Dict[str, ExtractedEntity] = {}

        for ent in entities:
            norm_name = self.normalize_name(ent.name)
            canon_name = canonical_map.get(ent.name, canonical_map.get(norm_name, norm_name))

            if canon_name in resolved_entities_dict:
                existing = resolved_entities_dict[canon_name]
                # Merge aliases
                existing_aliases = set(existing.properties.get("aliases", []))
                if ent.name != canon_name:
                    existing_aliases.add(ent.name)
                for a in ent.properties.get("aliases", []):
                    existing_aliases.add(a)
                if canon_name in alias_registry:
                    existing_aliases.update(alias_registry[canon_name])
                existing.properties["aliases"] = sorted(list(existing_aliases))
                # Update confidence
                existing.confidence = max(existing.confidence, ent.confidence)
            else:
                new_aliases = set(ent.properties.get("aliases", []))
                if ent.name != canon_name:
                    new_aliases.add(ent.name)
                if canon_name in alias_registry:
                    new_aliases.update(alias_registry[canon_name])

                props = ent.properties.copy()
                props["aliases"] = sorted(list(new_aliases))

                resolved_entities_dict[canon_name] = ExtractedEntity(
                    name=canon_name,
                    entity_type=ent.entity_type,
                    source_chunk_id=ent.source_chunk_id,
                    properties=props,
                    confidence=ent.confidence,
                )

        resolved_relations: List[ExtractedRelation] = []
        for rel in relations:
            src_norm = self.normalize_name(rel.source_entity)
            tgt_norm = self.normalize_name(rel.target_entity)

            canon_src = canonical_map.get(rel.source_entity, canonical_map.get(src_norm, src_norm))
            canon_tgt = canonical_map.get(rel.target_entity, canonical_map.get(tgt_norm, tgt_norm))

            # Avoid self-loops if canonicalization merged both nodes
            if canon_src == canon_tgt:
                continue

            resolved_relations.append(
                ExtractedRelation(
                    source_entity=canon_src,
                    source_type=rel.source_type,
                    relation_type=rel.relation_type,
                    target_entity=canon_tgt,
                    target_type=rel.target_type,
                    source_chunk_id=rel.source_chunk_id,
                    description=rel.description,
                    confidence=rel.confidence,
                )
            )

        return list(resolved_entities_dict.values()), resolved_relations
