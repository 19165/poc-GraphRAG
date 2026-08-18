from difflib import SequenceMatcher
from typing import List, Dict, Tuple
from src.generation.schema import Citation, VerificationStatus, VerificationReport
from src.retrieval.hybrid_retriever import GroundedContextChunk
from src.config.logger import logger


class CitationVerifier:
    """
    Two-Stage Citation & Hallucination Guardrail.
    Verifies that all LLM-cited quotes and chunk references strictly exist in the retrieved context.
    Calculates empirical Faithfulness Score and flags hallucinations.
    """

    def __init__(self, fuzzy_match_threshold: float = 0.70):
        self.fuzzy_match_threshold = fuzzy_match_threshold

    def _fuzzy_substring_score(self, needle: str, haystack: str) -> float:
        """
        Calculates best substring match score between a quote (needle) and source text (haystack).
        """
        clean_needle = needle.strip().lower()
        clean_haystack = haystack.strip().lower()

        if not clean_needle:
            return 0.0

        # Exact substring containment
        if clean_needle in clean_haystack:
            return 1.0

        # Best sliding window fuzzy match
        n_len = len(clean_needle)
        h_len = len(clean_haystack)

        if h_len <= n_len:
            return SequenceMatcher(None, clean_needle, clean_haystack).ratio()

        # Step through haystack with window size around needle length
        step = max(1, n_len // 4)
        best_ratio = 0.0

        for i in range(0, h_len - n_len + 1, step):
            window = clean_haystack[i : i + n_len + step]
            ratio = SequenceMatcher(None, clean_needle, window).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                if best_ratio > 0.95:
                    break

        return best_ratio

    def verify_citations(
        self,
        citations: List[Citation],
        retrieved_chunks: List[GroundedContextChunk],
    ) -> Tuple[List[Citation], VerificationReport]:
        """
        Verifies a list of citations against retrieved ground-truth chunks.
        Enriches citations with true metadata and returns verified list + verification report.
        """
        chunk_map: Dict[str, GroundedContextChunk] = {c.chunk_id: c for c in retrieved_chunks}
        verified_citations: List[Citation] = []
        report_details = []

        verified_count = 0
        flagged_count = 0

        for cit in citations:
            target_chunk = chunk_map.get(cit.chunk_id)

            if target_chunk is None:
                # Chunk ID not found in retrieved chunks -> Hallucination Flag
                cit.status = VerificationStatus.UNVERIFIED_FLAGGED
                cit.similarity_with_source = 0.0
                flagged_count += 1
                report_details.append({
                    "citation_id": cit.citation_id,
                    "chunk_id": cit.chunk_id,
                    "verdict": "FAILED_CHUNK_NOT_IN_CONTEXT",
                    "quote": cit.quote,
                })
                verified_citations.append(cit)
                continue

            # Populate canonical metadata from ground-truth chunk
            cit.chapter_title = target_chunk.chapter_title or cit.chapter_title
            cit.page_number = target_chunk.page_number or cit.page_number

            # Check text quote against chunk content
            sim_score = self._fuzzy_substring_score(cit.quote, target_chunk.content)
            cit.similarity_with_source = round(sim_score, 4)

            if sim_score >= 0.85:
                cit.status = VerificationStatus.VERIFIED
                verified_count += 1
                verdict = "VERIFIED_EXACT"
            elif sim_score >= self.fuzzy_match_threshold:
                cit.status = VerificationStatus.PARTIALLY_VERIFIED
                verified_count += 1
                verdict = "VERIFIED_PARAPHRASED"
            else:
                cit.status = VerificationStatus.UNVERIFIED_FLAGGED
                flagged_count += 1
                verdict = "FLAGGED_QUOTE_MISMATCH"

            report_details.append({
                "citation_id": cit.citation_id,
                "chunk_id": cit.chunk_id,
                "verdict": verdict,
                "similarity_score": cit.similarity_with_source,
                "quote": cit.quote,
            })
            verified_citations.append(cit)

        total = len(citations)
        faithfulness = (verified_count / total) if total > 0 else 1.0
        hallucination = flagged_count > 0

        report = VerificationReport(
            total_citations=total,
            verified_citations=verified_count,
            flagged_citations=flagged_count,
            faithfulness_score=round(faithfulness, 4),
            hallucination_detected=hallucination,
            details=report_details,
        )

        return verified_citations, report
