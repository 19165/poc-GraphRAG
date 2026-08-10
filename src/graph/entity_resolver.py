import os
import re
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple
import networkx as nx
import numpy as np
from difflib import SequenceMatcher
import ollama

# Set HF offline mode
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    HuggingFaceEmbeddings = None

class EntityResolver:
    """
    EntityResolver handles post-processing entity resolution and normalization on the GraphStore.
    It implements:
    1. Type-filtered blocking.
    2. Hybrid similarity scoring (Dense Embeddings + Jaro-Winkler).
    3. Graph-enriched LLM resolution (Names + Attributes + 1-Hop Relations).
    4. Caching using alias_map.json.
    5. Vector chunk metadata annotation alignment.
    """
    def __init__(
        self, 
        graph: nx.MultiDiGraph, 
        alias_map_path: str = None,
        embedding_model_name: str = "BAAI/bge-m3"
    ):
        self.graph = graph
        
        project_root = Path(__file__).resolve().parent.parent.parent
        if not alias_map_path:
            self.alias_map_path = project_root / "notebooks" / "data" / "processed" / "alias_map.json"
        else:
            self.alias_map_path = Path(alias_map_path)
            
        # Load caching alias map
        self.alias_map = {}
        if self.alias_map_path.exists():
            try:
                with open(self.alias_map_path, "r", encoding="utf-8") as f:
                    self.alias_map = json.load(f)
            except Exception as e:
                print(f"[Resolver Warning] Failed to load alias map: {e}")
                
        # Initialize Embeddings model offline
        self.embeddings = None
        if HuggingFaceEmbeddings:
            try:
                print(f"[Resolver] Initializing embeddings model '{embedding_model_name}' offline...")
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=embedding_model_name,
                    model_kwargs={"local_files_only": True}
                )
            except Exception as e:
                print(f"[Resolver Warning] Failed to initialize embeddings offline: {e}. Falling back to string-only similarity.")
        else:
            print("[Resolver Warning] langchain_huggingface not installed. Falling back to string-only similarity.")

    def save_alias_map(self) -> None:
        """Saves current alias_map to file."""
        try:
            self.alias_map_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.alias_map_path, "w", encoding="utf-8") as f:
                json.dump(self.alias_map, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Resolver Error] Failed to save alias map: {e}")

    def _string_similarity(self, s1: str, s2: str) -> float:
        """Calculates SequenceMatcher similarity ratio (highly similar to Jaro-Winkler)."""
        return SequenceMatcher(None, s1.lower(), s2.lower()).ratio()

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """Calculates cosine similarity between two dense vectors."""
        v1_arr = np.array(v1)
        v2_arr = np.array(v2)
        dot = np.dot(v1_arr, v2_arr)
        norm1 = np.linalg.norm(v1_arr)
        norm2 = np.linalg.norm(v2_arr)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(dot / (norm1 * norm2))

    def _calculate_hybrid_score(
        self, 
        name1: str, 
        name2: str, 
        emb1: List[float] = None, 
        emb2: List[float] = None,
        w_emb: float = 0.6,
        w_str: float = 0.4
    ) -> float:
        """Computes weighted hybrid similarity score."""
        str_sim = self._string_similarity(name1, name2)
        if emb1 is not None and emb2 is not None:
            cos_sim = self._cosine_similarity(emb1, emb2)
            return w_emb * cos_sim + w_str * str_sim
        return str_sim # Fallback to string only

    def merge_nodes(self, duplicate: str, canonical: str) -> None:
        """
        Merges duplicate node into canonical node.
        Consolidates node properties, redirects all edges, and removes duplicate node.
        """
        if not self.graph.has_node(duplicate) or not self.graph.has_node(canonical):
            return

        # 1. Merge properties
        dup_attrs = self.graph.nodes[duplicate]
        can_attrs = self.graph.nodes[canonical]
        for k, v in dup_attrs.items():
            if v and (k not in can_attrs or not can_attrs[k]):
                can_attrs[k] = v

        # 2. Redirect incoming edges: (src) -> (duplicate) becomes (src) -> (canonical)
        in_edges = list(self.graph.in_edges(duplicate, keys=True, data=True))
        for src, _, key, data in in_edges:
            actual_src = canonical if src == duplicate else src
            if not self.graph.has_edge(actual_src, canonical, key=key):
                self.graph.add_edge(actual_src, canonical, key=key, **data)

        # 3. Redirect outgoing edges: (duplicate) -> (tgt) becomes (canonical) -> (tgt)
        out_edges = list(self.graph.out_edges(duplicate, keys=True, data=True))
        for _, tgt, key, data in out_edges:
            actual_tgt = canonical if tgt == duplicate else tgt
            if not self.graph.has_edge(canonical, actual_tgt, key=key):
                self.graph.add_edge(canonical, actual_tgt, key=key, **data)

        # 4. Remove duplicate node
        self.graph.remove_node(duplicate)
        print(f"[Resolver] Merged duplicate node '{duplicate}' into canonical node '{canonical}'")

    def _get_node_neighborhood_summary(self, node_id: str) -> List[str]:
        """Formats 1-Hop neighborhood context for a node."""
        summary = []
        # Outgoing edges
        for target in self.graph.successors(node_id):
            edge_data = self.graph.get_edge_data(node_id, target)
            for rel_key, rel_props in edge_data.items():
                tgt_type = self.graph.nodes[target].get("type", "Entity")
                summary.append(f"{node_id} --({rel_props.get('relation', rel_key)})--> {target} ({tgt_type})")
        # Incoming edges
        for source in self.graph.predecessors(node_id):
            edge_data = self.graph.get_edge_data(source, node_id)
            for rel_key, rel_props in edge_data.items():
                src_type = self.graph.nodes[source].get("type", "Entity")
                summary.append(f"{source} ({src_type}) --({rel_props.get('relation', rel_key)})--> {node_id}")
        return summary

    def _build_disjoint_clusters(self, candidate_pairs: List[Tuple[str, str]]) -> List[Set[str]]:
        """Groups candidate pairs into disjoint clusters."""
        clusters = []
        for u, v in candidate_pairs:
            matched_clusters = []
            for i, cluster in enumerate(clusters):
                if u in cluster or v in cluster:
                    matched_clusters.append(i)
                    
            if not matched_clusters:
                clusters.append({u, v})
            elif len(matched_clusters) == 1:
                clusters[matched_clusters[0]].update([u, v])
            else:
                # Merge multiple matched clusters
                merged_cluster = set([u, v])
                new_clusters = []
                for idx, c in enumerate(clusters):
                    if idx in matched_clusters:
                        merged_cluster.update(c)
                    else:
                        new_clusters.append(c)
                new_clusters.append(merged_cluster)
                clusters = new_clusters
        return clusters

    async def _resolve_cluster_with_llm(
        self, 
        cluster: Set[str], 
        client: ollama.AsyncClient, 
        model_name: str
    ) -> Dict[str, Any]:
        """Queries LLM to resolve candidates and select canonical name + merged properties."""
        cluster_list = list(cluster)
        
        # Build structured JSON representations for LLM
        candidates_data = []
        for node in cluster_list:
            attrs = self.graph.nodes[node]
            neighbors = self._get_node_neighborhood_summary(node)
            candidates_data.append({
                "name": node,
                "type": attrs.get("type"),
                "attributes": {k: v for k, v in attrs.items() if k not in ["type", "source_ref"]},
                "neighborhood": neighbors
            })
            
        system_prompt = (
            "You are an expert Entity Resolution system. Your task is to analyze a list of candidate entity nodes "
            "extracted from a Knowledge Graph and decide if they represent the same real-world entity.\n\n"
            
            "### RULES:\n"
            "1. Candidates represent the same entity if they are spelling variations, nicknames, or abbreviations "
            "   of the same real-world person, unit, or thing in context (e.g. 'Tenka' and 'Tenka Osaki', 'Asahi' and 'Asahi Serizawa').\n"
            "2. Decide 'is_duplicate' (true/false).\n"
            "3. If 'is_duplicate' is true, select the most complete, formal name as the 'canonical_name'.\n"
            "4. Merge all properties from the candidates into a single 'merged_properties' dictionary.\n"
            "5. Output ONLY valid, parsable JSON matching the template below. Do not include markdown or explanations.\n\n"
            
            "### JSON RESPONSE TEMPLATE:\n"
            "{\n"
            "  \"is_duplicate\": true,\n"
            "  \"canonical_name\": \"Canonical Entity Name\",\n"
            "  \"merged_properties\": {\n"
            "    \"property_key\": \"merged_value\"\n"
            "  }\n"
            "}"
        )
        
        prompt = f"Analyze these candidate duplicate nodes and determine if they should be resolved:\n\n{json.dumps(candidates_data, ensure_ascii=False, indent=2)}"
        
        try:
            response = await client.generate(
                model=model_name,
                prompt=prompt,
                system=system_prompt,
                options={"temperature": 0.0}
            )
            response_text = response.get("response", "").strip()
            
            # Clean and parse JSON
            curly_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if curly_match:
                json_str = curly_match.group(0).strip()
            else:
                json_str = response_text
                
            return json.loads(json_str)
        except Exception as e:
            print(f"[LLM Resolution Error] Failed to resolve cluster {cluster}: {e}")
            return {"is_duplicate": False}

    async def resolve_entities_hybrid(
        self, 
        model_name: str = "gemma4:cloud", 
        host: str = "http://localhost:11434",
        threshold: float = 0.82
    ) -> int:
        """
        Runs the full Entity Resolution pipeline:
        1. Type-filtered blocking & hybrid similarity clustering.
        2. Caching mapping lookups.
        3. LLM-based verification and merging.
        """
        client = ollama.AsyncClient(host=host)
        
        # 1. Group nodes by Entity Type
        nodes_by_type = {}
        for node, attrs in self.graph.nodes(data=True):
            n_type = attrs.get("type")
            if n_type:
                nodes_by_type.setdefault(n_type, []).append(node)
                
        candidate_pairs = []
        
        # 2. Perform Blocking & Hybrid Similarity for each type
        for n_type, names in nodes_by_type.items():
            if len(names) <= 1:
                continue
                
            # Embed all names in batch if embeddings model is available
            embeddings_list = None
            if self.embeddings:
                try:
                    embeddings_list = self.embeddings.embed_documents(names)
                except Exception as e:
                    print(f"[Resolver Warning] Failed to embed names of type {n_type}: {e}. Using string only.")
            
            # Calculate pairwise similarity
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    name1, name2 = names[i], names[j]
                    
                    # Skip check if already cached as alias
                    if self.alias_map.get(name1) == name2 or self.alias_map.get(name2) == name1:
                        candidate_pairs.append((name1, name2))
                        continue
                        
                    emb1 = embeddings_list[i] if embeddings_list else None
                    emb2 = embeddings_list[j] if embeddings_list else None
                    
                    score = self._calculate_hybrid_score(name1, name2, emb1, emb2)
                    
                    # Word boundary segments safety check for Idol names
                    # Ensures we don't accidentally match completely different names because of high cosine similarity
                    if n_type == "Idol":
                        segs1 = [s.lower() for s in name1.split()]
                        segs2 = [s.lower() for s in name2.split()]
                        # Only allow if one is a word-segment of another
                        is_segment = any(s in segs2 for s in segs1) or any(s in segs1 for s in segs2)
                        if not is_segment:
                            continue
                            
                    if score >= threshold:
                        candidate_pairs.append((name1, name2))
                        
        if not candidate_pairs:
            print("[Resolver] No duplicate candidate pairs found.")
            return 0
            
        # Group pairs into disjoint clusters
        clusters = self._build_disjoint_clusters(candidate_pairs)
        print(f"[Resolver] Found {len(clusters)} candidate clusters for resolution.")
        
        merges_done = 0
        import re
        
        # 3. Resolve each cluster
        for cluster in clusters:
            print(f"[Resolver] Processing cluster: {cluster}")
            
            # Check Cache first
            cached_canonical = None
            for item in cluster:
                if item in self.alias_map:
                    cached_canonical = self.alias_map[item]
                    break
                    
            if cached_canonical and self.graph.has_node(cached_canonical):
                print(f"[Resolver Cache Hit] Found cached canonical mapping to '{cached_canonical}'")
                for duplicate in cluster:
                    if duplicate != cached_canonical:
                        self.merge_nodes(duplicate, cached_canonical)
                        self.alias_map[duplicate] = cached_canonical
                        merges_done += 1
                continue
                
            # If not in cache, ask LLM
            llm_result = await self._resolve_cluster_with_llm(cluster, client, model_name)
            
            if llm_result.get("is_duplicate") and llm_result.get("canonical_name"):
                canonical = llm_result["canonical_name"].strip()
                merged_props = llm_result.get("merged_properties", {})
                
                # Make sure canonical exists in cluster, or add it as a new node
                if not self.graph.has_node(canonical):
                    # Pick type from first item in cluster
                    sample_node = list(cluster)[0]
                    node_type = self.graph.nodes[sample_node].get("type", "Entity")
                    self.graph.add_node(canonical, type=node_type, **merged_props)
                    print(f"[Resolver] Created new canonical node '{canonical}' of type '{node_type}'")
                    
                # Update attributes on canonical
                if merged_props:
                    self.graph.nodes[canonical].update(merged_props)
                    
                # Merge duplicates
                for duplicate in cluster:
                    if duplicate != canonical:
                        self.merge_nodes(duplicate, canonical)
                        self.alias_map[duplicate] = canonical
                        merges_done += 1
            else:
                print(f"[Resolver] Cluster {cluster} evaluated as non-duplicate by LLM.")
                
        # Save updated cache alias map
        self.save_alias_map()
        return merges_done

    def annotate_chunks_metadata(self, chunks_file_path: str) -> int:
        """
        Scans all text chunks in chunks.jsonl, identifies which sections they belong to,
        and annotates their metadata with list of resolved canonical entities.
        
        Returns:
            int: Number of chunks successfully annotated.
        """
        chunks_path = Path(chunks_file_path)
        if not chunks_path.exists():
            print(f"[Resolver Error] Chunks file not found at {chunks_path}")
            return 0
            
        print(f"[Resolver] Annotating canonical entities on chunks metadata in {chunks_path.name}...")
        
        # Load all chunks
        chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line))
                
        # Build mapping from sections to canonical nodes in graph
        # For each node, find its source references (from attributes)
        node_source_map = {}
        for node, attrs in self.graph.nodes(data=True):
            source_ref = attrs.get("source_ref")
            if source_ref:
                # E.g. "project-imas_wiki_Amana_Osaki.md#Amana Osaki -> Biographies -> ..."
                node_source_map.setdefault(source_ref, []).append(node)
                
        # Map chunks to canonical entities
        annotations_count = 0
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            source_file = meta.get("source_file")
            
            # Construct possible matching headers
            header_keys = sorted([k for k in meta.keys() if k.startswith("Header_")])
            header_path_str = " -> ".join([meta[hk] for hk in header_keys if meta[hk]])
            
            # Form reference string
            chunk_source_ref = f"{source_file}#{header_path_str}"
            
            associated_entities = set()
            
            # Check matching section reference directly
            if chunk_source_ref in node_source_map:
                associated_entities.update(node_source_map[chunk_source_ref])
                
            # Check substring matches on section references (in case chunks split covers sub-headers)
            for ref_str, nodes in node_source_map.items():
                if ref_str.startswith(chunk_source_ref) or chunk_source_ref.startswith(ref_str):
                    associated_entities.update(nodes)
                    
            if associated_entities:
                meta["associated_entities"] = sorted(list(associated_entities))
                annotations_count += 1
                
        # Save chunks file back
        with open(chunks_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                
        print(f"[Resolver] Annotated {annotations_count} / {len(chunks)} chunks with canonical entities.")
        return annotations_count
