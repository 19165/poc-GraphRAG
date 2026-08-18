import json
import re
from typing import Any, Dict, Optional, Type, TypeVar
from pydantic import BaseModel

try:
    import json_repair
except ImportError:
    json_repair = None

T = TypeVar("T", bound=BaseModel)


def extract_and_heal_json(text: str) -> Optional[Dict[str, Any]]:
    """
    Extracts, heals, and parses JSON from raw LLM text outputs.
    Handles markdown blocks, unescaped quotes, trailing commas, and unclosed braces.
    """
    if not text:
        return None

    # 1. First attempt: check if json_repair library is available
    if json_repair is not None:
        try:
            repaired = json_repair.repair_json(text, return_objects=True)
            if isinstance(repaired, dict):
                return repaired
            elif isinstance(repaired, list) and repaired and isinstance(repaired[0], dict):
                return {"items": repaired}
        except Exception:
            pass

    # 2. Extract content from markdown code block ```json ... ``` or ``` ... ```
    code_block_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    candidate_str = code_block_match.group(1) if code_block_match else text

    # 3. Find outermost curly braces { ... }
    first_brace = candidate_str.find("{")
    last_brace = candidate_str.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate_str = candidate_str[first_brace : last_brace + 1]

    # 4. Standard json.loads attempt
    try:
        return json.loads(candidate_str)
    except json.JSONDecodeError:
        pass

    # 5. Regex-based heuristic healing
    healed = candidate_str

    # Remove trailing commas before } or ]
    healed = re.sub(r",\s*([}\]])", r"\1", healed)

    # Fix unescaped newlines within string literals
    # Replace single quotes around keys/values with double quotes if needed
    healed = re.sub(r"(?<=\{|\,)\s*'([^']+)'\s*:", r'"\1":', healed)

    # Attempt to balance open braces/brackets
    open_braces = healed.count("{") - healed.count("}")
    open_brackets = healed.count("[") - healed.count("]")

    if open_brackets > 0:
        healed = healed + ("]" * open_brackets)
    if open_braces > 0:
        healed = healed + ("}" * open_braces)

    try:
        return json.loads(healed)
    except json.JSONDecodeError:
        # Last resort: try json_repair on candidate string if it failed earlier
        if json_repair is not None:
            try:
                res = json_repair.loads(healed)
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        return None


def parse_llm_json_to_pydantic(text: str, model_cls: Type[T]) -> Optional[T]:
    """
    Parses LLM text and validates it into a Pydantic model.
    """
    raw_dict = extract_and_heal_json(text)
    if not raw_dict:
        return None

    try:
        return model_cls.model_validate(raw_dict)
    except Exception as e:
        # If wrapped under extra keys (e.g. data: {...})
        for v in raw_dict.values():
            if isinstance(v, dict):
                try:
                    return model_cls.model_validate(v)
                except Exception:
                    continue
        return None
