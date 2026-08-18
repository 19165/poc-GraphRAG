from typing import Optional, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from src.routing.schema import QueryIntent, RoutingResult
from src.extraction.json_healer import parse_llm_json_to_pydantic, extract_and_heal_json
from src.config.logger import logger


class IntentRouter:
    """
    Lightweight Query Intent Router powered by LangChain (LCEL) and ChatOllama.
    Classifies questions into:
    - GRAPH: Multi-hop relations, component connections, comparisons, concept aggregations
    - VECTOR: Fact definitions, single-fact lookups, text explanations
    - HYBRID: Complex questions needing both structural relationships and detailed narrative
    - OUT_OF_SCOPE: Irrelevant chit-chat or out of textbook scope
    Also extracts focus entity names for Parameterized Cypher execution.
    """

    def __init__(
        self,
        model_name: str = "gemma4:cloud",
        ollama_host: str = "http://localhost:11434",
    ):
        self.model_name = model_name
        self.ollama_host = ollama_host

        # LangChain ChatOllama Client
        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.ollama_host,
            temperature=0.0,
        )

        # LangChain Prompt Template
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an expert Query Intent Classification and Entity Extraction Router for a Technical Enterprise GraphRAG system.
Given a user query about a technical textbook, determine the most optimal retrieval path:

1. "GRAPH": Questions asking about relationships, multi-hop connections, component dependencies, comparisons between entities, or structural hierarchy (e.g. "What models use Graph Convolution?", "How does GNN compare to MLP?", "What tools are used for Link Prediction?").
2. "VECTOR": Questions asking for semantic definitions, single-fact explanations, or specific narrative descriptions (e.g. "What is the definition of Self-Attention?", "Explain the training loss function on page 4").
3. "HYBRID": Broad questions that require both relational structure across components AND in-depth passage explanations (e.g. "How does RAG integrate with Intelligent Agents and what prompt methods are used?").
4. "OUT_OF_SCOPE": Greetings, general pleasantries, or questions completely unrelated to the textbook.

Also extract the 1-3 primary "focus_entities" (canonical technical names, e.g. "Retrieval-Augmented Generation", "Graph Neural Network", "Intelligent Agent").

Recommend a template from:
- "ENTITY_SUBGRAPH_2HOP": General multi-hop exploration around entities.
- "ENTITY_USAGE_DEPENDENCY": Questions about what tools, methods, or models USE other concepts.
- "ENTITY_COMPARISON": Questions comparing two or more models/methods.
- "DOCO_HIERARCHICAL_CONTEXT": Questions asking about chapter/section outline or sequential reading.

Output MUST strictly be valid JSON inside ```json ... ``` matching:
```json
{{
  "intent": "GRAPH" | "VECTOR" | "HYBRID" | "OUT_OF_SCOPE",
  "confidence": 0.95,
  "focus_entities": ["Entity Name 1", "Entity Name 2"],
  "recommended_template": "ENTITY_SUBGRAPH_2HOP",
  "reasoning": "Brief explanation of routing decision"
}}
```""",
                ),
                ("user", 'User Question: "{question}"'),
            ]
        )

        # LCEL Chain (Prompt | LLM | StrOutputParser)
        self.chain = self.prompt | self.llm | StrOutputParser()

    async def route_query(self, query: str) -> RoutingResult:
        """
        Classifies a user query and extracts focus entities using LangChain LCEL.
        Defaults safely to HYBRID if confidence is low or extraction fails.
        """
        clean_query = query.strip()
        if not clean_query or len(clean_query) < 3:
            return RoutingResult(
                intent=QueryIntent.OUT_OF_SCOPE,
                confidence=1.0,
                reasoning="Empty or trivial query",
            )

        try:
            # Execute async LCEL chain
            raw_text = await self.chain.ainvoke({"question": clean_query})
            parsed = extract_and_heal_json(raw_text)

            if parsed and "intent" in parsed:
                intent_str = str(parsed.get("intent", "HYBRID")).upper()
                if intent_str not in QueryIntent.__members__:
                    intent_str = "HYBRID"

                confidence = float(parsed.get("confidence", 0.85))
                # Fallback to HYBRID if confidence is low
                if confidence < 0.70 and intent_str != "OUT_OF_SCOPE":
                    intent_str = "HYBRID"

                focus_entities = parsed.get("focus_entities", [])
                if isinstance(focus_entities, str):
                    focus_entities = [focus_entities]

                return RoutingResult(
                    intent=QueryIntent(intent_str),
                    confidence=confidence,
                    focus_entities=[str(e).strip() for e in focus_entities if str(e).strip()],
                    recommended_template=parsed.get("recommended_template"),
                    reasoning=parsed.get("reasoning", ""),
                )

        except Exception as e:
            logger.warning(f"⚠️ Intent routing exception: {e}. Falling back to HYBRID.")

        # Default fallback
        return RoutingResult(
            intent=QueryIntent.HYBRID,
            confidence=0.75,
            focus_entities=[],
            recommended_template="ENTITY_SUBGRAPH_2HOP",
            reasoning="Fallback to HYBRID due to routing uncertainty.",
        )
