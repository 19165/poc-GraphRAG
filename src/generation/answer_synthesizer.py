import time
from typing import Optional, List, Dict, Any
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from src.retrieval.hybrid_retriever import HybridRetriever, HybridRetrievalContext, GroundedContextChunk
from src.retrieval.graph_retriever import GraphFact
from src.generation.schema import SynthesizedAnswer, Citation, VerificationStatus
from src.generation.prompt_templates import dual_stream_chat_prompt, OUT_OF_SCOPE_RESPONSE_TEMPLATE
from src.generation.citation_verifier import CitationVerifier
from src.extraction.json_healer import extract_and_heal_json
from src.routing.schema import QueryIntent
from src.config.logger import logger


class AnswerSynthesizer:
    """
    End-to-End LangChain Answer Synthesizer with Dual-Stream Evidence and Two-Stage Citation Verification.
    Orchestrates:
    1. Multi-Source Hybrid Retrieval (Neo4j Knowledge Graph + pgvector BGE-M3 + Reranker)
    2. Dual-Stream Prompt Assembly
    3. LLM Response Generation (ChatOllama / LCEL)
    4. Two-Stage Citation Grounding & Hallucination Guardrail Verification
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        model_name: str = "gemma4:cloud",
        ollama_host: str = "http://localhost:11434",
        temperature: float = 0.1,
        verifier: Optional[CitationVerifier] = None,
    ):
        self.retriever = retriever
        self.model_name = model_name
        self.ollama_host = ollama_host
        self.temperature = temperature
        self.verifier = verifier or CitationVerifier()

        # LangChain ChatOllama Client
        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.ollama_host,
            temperature=self.temperature,
        )

        # LCEL Generation Chain
        self.chain = dual_stream_chat_prompt | self.llm | StrOutputParser()

    def _format_graph_context(self, facts: List[GraphFact]) -> str:
        """Formats structured graph relationships into clean bullet points."""
        if not facts:
            return "No explicit Knowledge Graph relationships found for this query."

        lines = []
        for idx, f in enumerate(facts, start=1):
            source_tag = f" (Chunk: {f.source_chunk_id})" if f.source_chunk_id else ""
            lines.append(f"{idx}. ({f.source_entity}: {f.source_type}) -[{f.relation_type}]-> ({f.target_entity}: {f.target_type}){source_tag}")
        return "\n".join(lines)

    def _format_passage_context(self, chunks: List[GroundedContextChunk]) -> str:
        """Formats document passages with indexed citation identifiers."""
        if not chunks:
            return "No document text passages retrieved."

        blocks = []
        for idx, c in enumerate(chunks, start=1):
            header = f"[Passage {idx} | Chunk ID: {c.chunk_id} | {c.chapter_title} | Page {c.page_number}]"
            blocks.append(f"{header}\n{c.content}")
        return "\n\n".join(blocks)

    async def answer_question(
        self,
        question: str,
        filter_document_id: Optional[str] = None,
    ) -> SynthesizedAnswer:
        """
        Executes end-to-end question answering pipeline with full citation verification.
        """
        start_t = time.perf_counter()
        clean_q = question.strip()

        # Step 1: Multi-Source Hybrid Retrieval
        ctx: HybridRetrievalContext = await self.retriever.retrieve(
            query=clean_q,
            filter_document_id=filter_document_id,
        )

        # Handle Out-of-Scope queries cleanly
        if ctx.routing.intent == QueryIntent.OUT_OF_SCOPE:
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            return SynthesizedAnswer(
                query=clean_q,
                answer=OUT_OF_SCOPE_RESPONSE_TEMPLATE,
                citations=[],
                graph_evidence=[],
                intent_used="OUT_OF_SCOPE",
                confidence_score=1.0,
                faithfulness_score=1.0,
                is_grounded=True,
                execution_time_ms=round(elapsed_ms, 2),
            )

        # Step 2: Format Dual-Stream Context
        graph_text = self._format_graph_context(ctx.graph_facts)
        passage_text = self._format_passage_context(ctx.chunks)

        # Step 3: Execute LangChain LCEL Generation Chain
        raw_output = ""
        try:
            raw_output = await self.chain.ainvoke(
                {
                    "graph_context": graph_text,
                    "passage_context": passage_text,
                    "question": clean_q,
                }
            )
        except Exception as e:
            logger.error(f"❌ [AnswerSynthesizer] LLM Generation failed: {e}")
            raw_output = f'{{"answer": "Failed to synthesize answer due to LLM error: {str(e)}", "citations": [], "graph_evidence": []}}'

        # Step 4: JSON Extraction & Repair
        parsed_json = extract_and_heal_json(raw_output) or {}

        answer_text = parsed_json.get("answer", raw_output)
        raw_citations = parsed_json.get("citations", [])
        graph_evidence = parsed_json.get("graph_evidence", [])
        confidence = float(parsed_json.get("confidence_score", 0.90) or 0.90)

        # Convert raw citation dictionaries to Pydantic Citation models
        citation_objects: List[Citation] = []
        for idx, c_dict in enumerate(raw_citations, start=1):
            if isinstance(c_dict, dict):
                citation_objects.append(
                    Citation(
                        citation_id=int(c_dict.get("citation_id", idx) or idx),
                        chunk_id=str(c_dict.get("chunk_id", "")),
                        chapter_title=str(c_dict.get("chapter_title", "")),
                        page_number=int(c_dict.get("page_number", 1) or 1),
                        quote=str(c_dict.get("quote", "")),
                    )
                )

        # Step 5: Two-Stage Citation Verification & Guardrail
        verified_citations, verif_report = self.verifier.verify_citations(
            citations=citation_objects,
            retrieved_chunks=ctx.chunks,
        )

        elapsed_ms = (time.perf_counter() - start_t) * 1000

        return SynthesizedAnswer(
            query=clean_q,
            answer=answer_text,
            citations=verified_citations,
            graph_evidence=graph_evidence,
            intent_used=ctx.routing.intent.value,
            confidence_score=confidence,
            faithfulness_score=verif_report.faithfulness_score,
            is_grounded=not verif_report.hallucination_detected,
            execution_time_ms=round(elapsed_ms, 2),
        )
