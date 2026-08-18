from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class DoCoChunk(BaseModel):
    """
    Represents a granular text chunk within a Section.
    Shared ID is used across Neo4j and pgvector.
    """
    id: str = Field(..., description="Unique deterministic chunk ID, e.g. doc1_c1_s2_k0")
    document_id: str = Field(..., description="Reference to parent Document ID")
    chapter_id: str = Field(..., description="Reference to parent Chapter ID")
    section_id: str = Field(..., description="Reference to parent Section ID")
    chapter_title: str = Field(default="", description="Title of the Chapter")
    section_title: str = Field(default="", description="Title of the Section")
    page_number: int = Field(default=1, ge=1, description="1-indexed physical page number in PDF")
    content: str = Field(..., description="Raw text content of the chunk")
    token_count: int = Field(default=0, ge=0, description="Approximate token length")
    content_hash: str = Field(default="", description="SHA-256 hash of content for caching")
    next_chunk_id: Optional[str] = Field(default=None, description="Deterministic ID of sequential next chunk")


class DoCoSection(BaseModel):
    """Represents a Section or Subsection within a Chapter."""
    id: str = Field(..., description="Section unique ID, e.g. doc1_c1_s2")
    chapter_id: str = Field(..., description="Parent Chapter ID")
    title: str = Field(..., description="Section heading title")
    section_number: str = Field(default="", description="Section numbering, e.g. '2.1'")
    level: int = Field(default=2, ge=1, le=6, description="Heading depth level (1=H1, 2=H2, 3=H3)")
    chunks: List[DoCoChunk] = Field(default_factory=list, description="Ordered list of text chunks")


class DoCoChapter(BaseModel):
    """Represents a major Chapter in the textbook."""
    id: str = Field(..., description="Chapter unique ID, e.g. doc1_c1")
    document_id: str = Field(..., description="Parent Document ID")
    chapter_number: int = Field(default=1, ge=1, description="Chapter index/number")
    title: str = Field(..., description="Chapter title")
    sections: List[DoCoSection] = Field(default_factory=list, description="Ordered list of sections")


class DoCoDocument(BaseModel):
    """Represents the root Textbook/Document."""
    id: str = Field(..., description="Document unique slug ID, e.g. gnn_textbook_2024")
    title: str = Field(..., description="Full book title")
    author: Optional[str] = Field(default=None, description="Author or editor")
    year: Optional[int] = Field(default=None, description="Publication year")
    chapters: List[DoCoChapter] = Field(default_factory=list, description="Ordered chapters")

    def get_all_chunks(self) -> List[DoCoChunk]:
        """Flattens the DoCo tree into a sequential list of chunks."""
        all_chunks: List[DoCoChunk] = []
        for chap in self.chapters:
            for sec in chap.sections:
                all_chunks.extend(sec.chunks)
        return all_chunks


class ExtractedEntity(BaseModel):
    """Represents an extracted Domain Knowledge Graph Entity."""
    name: str = Field(..., description="Entity name or canonical term")
    entity_type: str = Field(..., description="Ontology type: Concept, Method, Model, Dataset, Metric, Task, Tool")
    source_chunk_id: str = Field(..., description="The Chunk ID where this entity was found")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Attributes like aliases, definition")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction confidence score")


class ExtractedRelation(BaseModel):
    """Represents an extracted Domain Relationship between two entities."""
    source_entity: str = Field(..., description="Canonical name of source entity")
    source_type: str = Field(..., description="Entity type of source")
    relation_type: str = Field(..., description="Ontology relation: USES, EVALUATED_ON, PROPOSES, PART_OF, EXTENDS, COMPARES_WITH, ADDRESSES")
    target_entity: str = Field(..., description="Canonical name of target entity")
    target_type: str = Field(..., description="Entity type of target")
    source_chunk_id: str = Field(..., description="Provenance Chunk ID supporting this relation")
    description: Optional[str] = Field(default=None, description="Short context sentence or reason")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction confidence score")


class ExtractionBatchResult(BaseModel):
    """Container for entities and relations extracted from a single chunk or document batch."""
    chunk_id: str = Field(..., description="Target Chunk ID")
    entities: List[ExtractedEntity] = Field(default_factory=list)
    relations: List[ExtractedRelation] = Field(default_factory=list)
