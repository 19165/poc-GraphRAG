from enum import Enum
from typing import List

class EntityType(str, Enum):
    AGENT_ARCHITECTURE = "AgentArchitecture"
    LLM = "LLM"
    TASK_DOMAIN = "TaskDomain"
    EVALUATION_METRIC = "EvaluationMetric"
    COMPONENT = "Component"
    DATASET = "Dataset"
    PAPER = "Paper"

class RelationshipType(str, Enum):
    USES_MODEL = "USES_MODEL"
    EVALUATED_ON = "EVALUATED_ON"
    ACHIEVES_METRIC = "ACHIEVES_METRIC"
    IMPLEMENTS_COMPONENT = "IMPLEMENTS_COMPONENT"
    INTRODUCED_IN = "INTRODUCED_IN"
    IMPROVES_UPON = "IMPROVES_UPON"
    COMPARES_TO = "COMPARES_TO"
    APPLIED_TO = "APPLIED_TO"
    REQUIRES = "REQUIRES"

# Utility lists for validation and strict LLM instruction prompts
VALID_ENTITIES: List[str] = [e.value for e in EntityType]
VALID_RELATIONSHIPS: List[str] = [r.value for r in RelationshipType]
