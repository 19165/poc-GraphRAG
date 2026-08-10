import os
import sys
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml
import ollama
from src.graph.graph_store import GraphStore

class TripleExtractor:
    """
    TripleExtractor uses an LLM (via Ollama AsyncClient) to extract entity nodes and 
    relationship edges (triples) from text. It uses a predefined Ontology Schema 
    (loaded from ontology_schema.yaml) to constrain relationship types and map 
    attributes directly to node properties, and heals malformed LLM outputs.
    """
    def __init__(
        self, 
        model_name: str = "gemma4:cloud", 
        host: str = "http://localhost:11434",
        schema_path: Optional[str] = None
    ):
        """
        Initializes the TripleExtractor.
        
        Args:
            model_name (str): The name of the LLM model in Ollama.
            host (str): The URL of the Ollama server.
            schema_path (str, optional): Path to the ontology_schema.yaml file.
        """
        self.model_name = model_name
        self.host = host
        self.client = ollama.AsyncClient(host=self.host)
        
        # Load Ontology Schema
        project_root = Path(__file__).resolve().parent.parent.parent
        if not schema_path:
            schema_path = project_root / "ontology_schema.yaml"
        else:
            schema_path = Path(schema_path)
            
        self.schema = {}
        if schema_path.exists():
            print(f"Loading Ontology Schema from {schema_path.resolve()}...")
            with open(schema_path, "r", encoding="utf-8") as f:
                self.schema = yaml.safe_load(f) or {}
        else:
            print(f"Warning: Ontology Schema file not found at {schema_path}. Running with empty schema constraint.")

    def _get_system_prompt(self) -> str:
        """Generates a dynamic system prompt based on the loaded Ontology Schema."""
        entity_types = self.schema.get("entity_types", {})
        relationship_types = self.schema.get("relationship_types", {})
        
        # Format allowed entities and properties
        entity_instructions = []
        for e_type, e_meta in entity_types.items():
            props = e_meta.get("properties", [])
            props_str = f" (Properties: {', '.join(props)})" if props else ""
            desc = e_meta.get("description", "")
            entity_instructions.append(f"- '{e_type}': {desc}{props_str}")
            
        # Format allowed relations
        relation_instructions = []
        for r_type, r_meta in relationship_types.items():
            desc = r_meta.get("description", "")
            relation_instructions.append(f"- '{r_type}': {desc}")
            
        entity_types_list = ", ".join(entity_types.keys())
        relation_types_list = ", ".join(relationship_types.keys())

        prompt = (
            "You are an expert Knowledge Graph builder. Your task is to extract entity nodes and relationships "
            "from the provided text based on a strict Ontology Schema.\n\n"
            
            "### STRICT ONTOLOGY SCHEMA CONSTRAINT\n"
            f"1. Allowed Entity Types: {entity_types_list}\n"
            f"2. Allowed Relationship Types: {relation_types_list}\n\n"
            
            "### ENTITY TYPES & THEIR SPECIFIC PROPERTIES:\n"
            + "\n".join(entity_instructions) + "\n\n"
            
            "### ALLOWED RELATIONSHIP TYPES:\n"
            + "\n".join(relation_instructions) + "\n\n"
            
            "### CRITICAL EXTRACTION RULES:\n"
            "1. DO NOT create nodes or edges for profile properties (such as Age, Height, Weight, Birthday, Blood Type, Handedness, Three Sizes).\n"
            "   Instead, you MUST store these values inside the 'properties' dictionary of the corresponding 'Idol' node.\n"
            "   - Example: For Amana Osaki who is 17 years old and voiced by Honoka Kuroki, you should output:\n"
            "     Node: { 'name': 'Amana Osaki', 'type': 'Idol', 'properties': { 'age': '17' } }\n"
            "     VoiceActor Node: { 'name': 'Honoka Kuroki', 'type': 'VoiceActor', 'properties': {} }\n"
            "     Relation: { 'source': 'Amana Osaki', 'relation': 'VOICED_BY', 'target': 'Honoka Kuroki' }\n"
            "   - DO NOT output a relation like Amana Osaki --(HAS_AGE)--> 17.\n"
            "2. Extract only real-world entities for node names (like name of person, unit, hobby, hometown, voice actor). Keep names clean and short.\n"
            "3. Only extract relations and nodes that are explicitly stated in the text.\n"
            "4. Output ONLY valid, parsable JSON matching the template below. Do not include markdown annotations, code blocks, or preamble.\n\n"
            "### JSON TEMPLATE:\n"
            "{\n"
            "  \"nodes\": [\n"
            "    {\n"
            "      \"name\": \"Entity Name\",\n"
            "      \"type\": \"EntityType\",\n"
            "      \"properties\": {\n"
            "        \"property_name\": \"value\"\n"
            "      }\n"
            "    }\n"
            "  ],\n"
            "  \"relations\": [\n"
            "    {\n"
            "      \"source\": \"Source Entity Name\",\n"
            "      \"relation\": \"RELATION_TYPE\",\n"
            "      \"target\": \"Target Entity Name\"\n"
            "    }\n"
            "  ]\n"
            "}"
        )
        return prompt

    def clean_and_parse_json(self, raw_text: str) -> Dict[str, Any]:
        """Extracts and parses JSON blocks from raw text, repairing common syntax errors."""
        raw_text_clean = raw_text.strip()
        
        md_json_match = re.search(r"```json\s*(.*?)\s*```", raw_text_clean, re.DOTALL)
        if md_json_match:
            json_str = md_json_match.group(1).strip()
        else:
            curly_match = re.search(r"\{.*\}", raw_text_clean, re.DOTALL)
            if curly_match:
                json_str = curly_match.group(0).strip()
            else:
                raise ValueError("No JSON object structure found in LLM response.")
                
        # Clean trailing commas
        json_str = re.sub(r",\s*([\}\]])", r"\1", json_str)
        return json.loads(json_str)

    def validate_and_sanitize(self, parsed_data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Self-validator and healer that strictly filters out non-ontology types
        and heals leaf-node attribute relationships into properties.
        """
        allowed_entities = self.schema.get("entity_types", {})
        allowed_relations = self.schema.get("relationship_types", {})
        
        sanitized_nodes = {}
        sanitized_relations = []
        
        # Helper map to heal attributes extracted as relations
        rel_to_prop_map = {
            "HAS_AGE": "age",
            "AGE": "age",
            "HAS_HEIGHT": "height",
            "HEIGHT": "height",
            "HAS_WEIGHT": "weight",
            "WEIGHT": "weight",
            "BORN_ON": "birthday",
            "BIRTHDAY": "birthday",
            "HAS_BLOOD_TYPE": "blood_type",
            "BLOOD_TYPE": "blood_type",
            "HAS_HANDEDNESS": "handedness",
            "HANDEDNESS": "handedness",
            "HAS_THREE_SIZES": "three_sizes",
            "THREE_SIZES": "three_sizes"
        }
        
        # 1. First Pass: Parse explicitly defined nodes
        nodes = parsed_data.get("nodes", [])
        if isinstance(nodes, list):
            for idx, node in enumerate(nodes):
                if isinstance(node, dict):
                    name = node.get("name")
                    n_type = node.get("type", "Entity").strip()
                    
                    # Match entity type case-insensitively
                    n_type_matched = None
                    for t in allowed_entities:
                        if t.lower() == n_type.lower():
                            n_type_matched = t
                            break
                            
                    if name and n_type_matched:
                        name_clean = name.strip()
                        props_raw = node.get("properties", {})
                        props_clean = {}
                        
                        allowed_props = allowed_entities[n_type_matched].get("properties", [])
                        if isinstance(props_raw, dict):
                            for p_key, p_val in props_raw.items():
                                for ap in allowed_props:
                                    if ap.lower() == p_key.lower() and p_val:
                                        props_clean[ap] = str(p_val).strip()
                                        break
                                        
                        sanitized_nodes[name_clean] = {
                            "name": name_clean,
                            "type": n_type_matched,
                            "properties": props_clean
                        }

        # 2. Second Pass: Parse relations and heal attributes extracted as edges
        relations = parsed_data.get("relations", parsed_data.get("relationships", []))
        if isinstance(relations, list):
            for idx, rel in enumerate(relations):
                if isinstance(rel, dict):
                    src = rel.get("source")
                    relation = rel.get("relation", "").strip().upper().replace(" ", "_")
                    tgt = rel.get("target")
                    
                    if src and relation and tgt:
                        src_clean = src.strip()
                        tgt_clean = tgt.strip()
                        
                        # Case A: Accidental property relation -> Heal it
                        if relation in rel_to_prop_map:
                            prop_key = rel_to_prop_map[relation]
                            if src_clean in sanitized_nodes:
                                sanitized_nodes[src_clean]["properties"][prop_key] = tgt_clean
                                print(f"[Healer] Auto-healed relation '{relation}' on '{src_clean}' -> saved value '{tgt_clean}' directly to properties.")
                            continue
                            
                        # Case B: Valid relation matching schema -> Keep it
                        rel_matched = None
                        for r_type in allowed_relations:
                            if r_type.upper() == relation:
                                rel_matched = r_type
                                break
                                
                        if rel_matched:
                            rel_meta = allowed_relations[rel_matched]
                            expected_src_type = rel_meta.get("source_type", "Entity")
                            expected_tgt_type = rel_meta.get("target_type", "Entity")
                            
                            # Auto-create missing nodes with schema types
                            if src_clean not in sanitized_nodes:
                                sanitized_nodes[src_clean] = {
                                    "name": src_clean,
                                    "type": expected_src_type,
                                    "properties": {}
                                }
                            if tgt_clean not in sanitized_nodes:
                                sanitized_nodes[tgt_clean] = {
                                    "name": tgt_clean,
                                    "type": expected_tgt_type,
                                    "properties": {}
                                }
                                
                            sanitized_relations.append({
                                "source": src_clean,
                                "relation": rel_matched,
                                "target": tgt_clean
                            })
                            
        # 3. Final Pass: filter out accidental leaf node attributes left in nodes list
        final_nodes = []
        attribute_types = {"age", "height", "weight", "birthday", "bloodtype", "handedness", "threesizes", "attribute"}
        for node_name, node_data in sanitized_nodes.items():
            if node_data["type"].lower() not in attribute_types:
                final_nodes.append(node_data)
                
        return {"nodes": final_nodes, "relations": sanitized_relations}

    async def extract_triples(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        """Async method that extracts nodes and links from a text block matching the schema ontology."""
        prompt = f"Extract all entities and relations from this text:\n\n{text}"
        
        try:
            response = await self.client.generate(
                model=self.model_name,
                prompt=prompt,
                system=self._get_system_prompt(),
                options={"temperature": 0.0}
            )
            
            response_text = response.get("response", "").strip()
            parsed_data = self.clean_and_parse_json(response_text)
            return self.validate_and_sanitize(parsed_data)
            
        except Exception as e:
            print(f"[Extraction Error] Failed to extract or parse JSON: {e}")
            return {"nodes": [], "relations": []}

    def add_to_graph_store(
        self, 
        extraction_results: Dict[str, List[Dict[str, Any]]], 
        graph_store: GraphStore,
        source_reference: Optional[str] = None
    ) -> int:
        """Commits extraction results (nodes & relations) into a GraphStore."""
        # Add nodes with properties
        for node_info in extraction_results.get("nodes", []):
            name = node_info.get("name")
            n_type = node_info.get("type", "Entity")
            properties = node_info.get("properties", {})
            if name:
                props = properties.copy()
                if source_reference:
                    props["source_ref"] = source_reference
                graph_store.add_node(name, n_type, properties=props)
                
        # Add relations
        added_count = 0
        for rel_info in extraction_results.get("relations", []):
            src = rel_info.get("source")
            rel = rel_info.get("relation")
            tgt = rel_info.get("target")
            
            if src and rel and tgt:
                props = {"source_ref": source_reference} if source_reference else {}
                graph_store.add_relation(src, rel, tgt, properties=props)
                added_count += 1
                
        return added_count
