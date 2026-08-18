from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QueryIntent(str, Enum):
    """Routing classification intent for incoming user questions."""
    GRAPH = "GRAPH"           # Multi-hop, relationship, dependency, structural navigation
    VECTOR = "VECTOR"         # Semantic definitions, single-fact QA, policy/text lookup
    HYBRID = "HYBRID"         # Both relational structure and granular passage detail needed
    OUT_OF_SCOPE = "OUT_OF_SCOPE"  # Irrelevant, greeting, or ungrounded questions


class RoutingResult(BaseModel):
    """Result of query classification and focus entity extraction."""
    intent: QueryIntent = Field(..., description="Classified retrieval route")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Routing confidence score")
    focus_entities: List[str] = Field(default_factory=list, description="Target entities identified in the query")
    recommended_template: Optional[str] = Field(
        default=None,
        description="Recommended Cypher template name (e.g. ENTITY_SUBGRAPH_2HOP, ENTITY_USAGE_DEPENDENCY)"
    )
    reasoning: str = Field(default="", description="Explanation for routing decision")


class QueryPayload(BaseModel):
    """Payload representing a user query and retrieval configuration."""
    question: str = Field(..., description="The user question to process")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of vector chunks to retrieve")
    max_hops: int = Field(default=2, ge=1, le=3, description="Graph traversal hop depth")
    filter_document_id: Optional[str] = Field(default=None, description="Optional document ID constraint")
