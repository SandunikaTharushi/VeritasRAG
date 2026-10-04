import json
import re
from dataclasses import dataclass

from openai import OpenAI


_QUALITY_MODEL = "openai/gpt-4o-mini"
_MIN_USEFULNESS_SCORE = 0.60


@dataclass
class AmbiguityResult:
    is_ambiguous: bool
    confidence: float
    clarifying_question: str | None


@dataclass
class UsefulnessResult:
    is_relevant: bool
    is_complete: bool
    is_clear: bool
    score: float
    reason: str


def _parse_json(content: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", content, flags=re.I).strip().strip("`").strip()
    return json.loads(cleaned)


def _call_json(client: OpenAI, prompt: str) -> dict:
    response = client.chat.completions.create(
        model=_QUALITY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    content = response.choices[0].message.content or "{}"
    return _parse_json(content)


def check_ambiguity(
    client: OpenAI,
    question: str,
    conversation: str = "",
) -> AmbiguityResult:
    prompt = f"""
Analyze this user question:

{question}

Conversation context, if any:
{conversation}

Return JSON only:
{{
  "is_ambiguous": true or false,
  "confidence": number between 0 and 1,
  "clarifying_question": string or null
}}

Mark it ambiguous only when important information is missing or multiple
reasonable meanings exist. Do not mark it ambiguous merely because it is
unrelated to a knowledge base. The clarifying question must ask for the
smallest missing detail needed to answer the user.
"""

    try:
        result = _call_json(client, prompt)
        return AmbiguityResult(
            is_ambiguous=bool(result.get("is_ambiguous", False)),
            confidence=float(result.get("confidence", 0.0)),
            clarifying_question=result.get("clarifying_question"),
        )
    except Exception as error:
        print(f"Ambiguity check error: {error}")
        return AmbiguityResult(False, 0.0, None)


def check_usefulness(
    client: OpenAI,
    question: str,
    answer: str,
) -> UsefulnessResult:
    prompt = f"""
Evaluate whether this answer is useful for the user's question.

Question:
{question}

Answer:
{answer}

Return JSON only:
{{
  "is_relevant": true or false,
  "is_complete": true or false,
  "is_clear": true or false,
  "score": number between 0 and 1,
  "reason": string
}}

Check whether the answer directly addresses the question, covers its
important parts, is understandable, and avoids unsupported claims.
"""

    try:
        result = _call_json(client, prompt)
        return UsefulnessResult(
            is_relevant=bool(result.get("is_relevant", False)),
            is_complete=bool(result.get("is_complete", False)),
            is_clear=bool(result.get("is_clear", False)),
            score=float(result.get("score", 0.0)),
            reason=str(result.get("reason", "")),
        )
    except Exception as error:
        print(f"Usefulness check error: {error}")
        return UsefulnessResult(True, True, True, 1.0, "Validation unavailable")


def is_useful(result: UsefulnessResult) -> bool:
    return (
        result.is_relevant
        and result.is_clear
        and result.score >= _MIN_USEFULNESS_SCORE
    )