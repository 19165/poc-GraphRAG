import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Set, Optional
import networkx as nx

class GraphStore:
    """
    GraphStore implements a lightweight, in-memory Knowledge Graph storage using NetworkX.
    It supports:
    1. Node and Edge creation with attributes (types, source document reference, etc.).
    2. Node-link JSON serialization/deserialization for persistence.
    3. MultiDiGraph representation allowing multiple relationship types between the same entities.
    4. Subgraph retrieval (1-hop / 2-hop neighborhoods) for contextual RAG augmentation.
    5. Serialization of subgraphs into natural language representations for LLMs.
    """
    def __init__(self, persist_path: Optional[str] = None):
        """
        Initializes the GraphStore.
        
        Args:
            persist_path (str, optional): Path to save/load the JSON representation of the graph.
        """
        self.persist_path = Path(persist_path) if persist_path else None
        self.graph = nx.MultiDiGraph()
        
        if self.persist_path and self.persist_path.exists():
            self.load()
            
    def add_node(self, node_id: str, node_type: str, properties: Optional[Dict[str, Any]] = None) -> None:
        """
        Adds a node to the Knowledge Graph.
        
        Args:
            node_id (str): The unique identifier/name of the entity (e.g., 'Amana Osaki').
            node_type (str): The type/category of the node (e.g., 'Idol', 'Unit', 'Hometown', 'Hobby').
            properties (dict, optional): Additional key-value attributes for the node.
        """
        node_id_clean = node_id.strip()
        props = properties.copy() if properties else {}
        props["type"] = node_type
        
        # If node already exists, merge properties
        if self.graph.has_node(node_id_clean):
            existing_props = self.graph.nodes[node_id_clean]
            existing_props.update(props)
        else:
            self.graph.add_node(node_id_clean, **props)
            
    def add_relation(
        self, 
        source: str, 
        relation: str, 
        target: str, 
        properties: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Adds a directed relation/edge between two nodes.
        
        Args:
            source (str): The source node (subject).
            relation (str): The type of relationship (predicate, e.g., 'MEMBER_OF_UNIT').
            target (str): The target node (object).
            properties (dict, optional): Attributes of the relationship (e.g., 'source_chunk_id').
        """
        source_clean = source.strip()
        target_clean = target.strip()
        relation_clean = relation.strip().upper()
        
        # Auto-create nodes if they don't exist, assigning a default type of 'Entity'
        if not self.graph.has_node(source_clean):
            self.add_node(source_clean, "Entity")
        if not self.graph.has_node(target_clean):
            self.add_node(target_clean, "Entity")
            
        edge_props = properties.copy() if properties else {}
        edge_props["relation"] = relation_clean
        
        # In MultiDiGraph, we can add multiple edges between same nodes
        # We use relation name as part of edge key to avoid exact duplicates
        self.graph.add_edge(source_clean, target_clean, key=relation_clean, **edge_props)

    def get_neighbors(self, node_id: str, depth: int = 1) -> List[Tuple[str, str, str, Dict[str, Any]]]:
        """
        Retrieves the neighborhood relations of a node up to a specified hop depth.
        
        Args:
            node_id (str): The node to start traversal from.
            depth (int): The number of hops to traverse (currently supports 1 or 2).
            
        Returns:
            list of tuples: [(source, relation, target, edge_properties), ...]
        """
        node_id_clean = node_id.strip()
        if not self.graph.has_node(node_id_clean):
            return []
            
        visited_edges = set()
        relations = []
        
        # 1-Hop Relations
        # Outgoing
        for target in self.graph.successors(node_id_clean):
            edge_data = self.graph.get_edge_data(node_id_clean, target)
            if edge_data:
                for rel_key, rel_props in edge_data.items():
                    edge_key = (node_id_clean, rel_key, target)
                    if edge_key not in visited_edges:
                        visited_edges.add(edge_key)
                        relations.append((node_id_clean, rel_props.get("relation", rel_key), target, rel_props))
        # Incoming
        for source in self.graph.predecessors(node_id_clean):
            edge_data = self.graph.get_edge_data(source, node_id_clean)
            if edge_data:
                for rel_key, rel_props in edge_data.items():
                    edge_key = (source, rel_key, node_id_clean)
                    if edge_key not in visited_edges:
                        visited_edges.add(edge_key)
                        relations.append((source, rel_props.get("relation", rel_key), node_id_clean, rel_props))
                        
        # 2-Hop Relations
        if depth > 1:
            hop1_nodes = {r[2] for r in relations if r[0] == node_id_clean} | {r[0] for r in relations if r[2] == node_id_clean}
            for intermediate_node in hop1_nodes:
                if intermediate_node == node_id_clean:
                    continue
                # Traverse outgoing from intermediate
                for target in self.graph.successors(intermediate_node):
                    if target == node_id_clean:
                        continue
                    edge_data = self.graph.get_edge_data(intermediate_node, target)
                    if edge_data:
                        for rel_key, rel_props in edge_data.items():
                            edge_key = (intermediate_node, rel_key, target)
                            if edge_key not in visited_edges:
                                visited_edges.add(edge_key)
                                relations.append((intermediate_node, rel_props.get("relation", rel_key), target, rel_props))
                # Traverse incoming to intermediate
                for source in self.graph.predecessors(intermediate_node):
                    if source == node_id_clean:
                        continue
                    edge_data = self.graph.get_edge_data(source, intermediate_node)
                    if edge_data:
                        for rel_key, rel_props in edge_data.items():
                            edge_key = (source, rel_key, intermediate_node)
                            if edge_key not in visited_edges:
                                visited_edges.add(edge_key)
                                relations.append((source, rel_props.get("relation", rel_key), intermediate_node, rel_props))
                                
        return relations

    def convert_relations_to_text(self, relations: List[Tuple[str, str, str, Dict[str, Any]]]) -> str:
        """
        Converts a list of graph relations into a natural language/textual context block
        suitable for feeding directly into LLM prompts.
        
        Args:
            relations (list): List of relation tuples retrieved from get_neighbors.
            
        Returns:
            str: Formatting text representation of relations.
        """
        if not relations:
            return "No matching knowledge graph relations found."
            
        lines = []
        for src, rel, tgt, props in relations:
            # Format clean predicate names
            rel_clean = rel.replace("_", " ").title()
            
            # Look up node types if available in internal graph
            src_type = self.graph.nodes[src].get("type", "Entity") if src in self.graph else "Entity"
            tgt_type = self.graph.nodes[tgt].get("type", "Entity") if tgt in self.graph else "Entity"
            
            line = f"- [{src}] ({src_type}) --({rel_clean})--> [{tgt}] ({tgt_type})"
            lines.append(line)
            
        return "\n".join(lines)

    def save(self, path: Optional[str] = None) -> None:
        """
        Serializes the NetworkX graph structure using the node-link format and saves to a JSON file.
        
        Args:
            path (str, optional): Target file path. Defaults to initialized persist_path.
        """
        target_path = Path(path) if path else self.persist_path
        if not target_path:
            raise ValueError("No persist_path specified for saving the graph.")
            
        target_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Use NetworkX built-in node_link_data helper
        data = nx.node_link_data(self.graph)
        
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            
    def load(self, path: Optional[str] = None) -> None:
        """
        Deserializes a node-link JSON file back into the NetworkX MultiDiGraph.
        
        Args:
            path (str, optional): Source file path. Defaults to initialized persist_path.
        """
        target_path = Path(path) if path else self.persist_path
        if not target_path or not target_path.exists():
            raise FileNotFoundError(f"Persist graph file not found at {target_path}")
            
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        # Use NetworkX built-in node_link_graph helper
        self.graph = nx.node_link_graph(data)
