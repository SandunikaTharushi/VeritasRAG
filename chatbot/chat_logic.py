"""VeritasRAG Chatbot — clean, reusable, library-grade RAG pipeline.

Combines three layers in one self-contained module with no UI dependency:
  1. Input filtering    (``input_filtering.InputGuardrail``)
  2. Section grounding  (embedding ranking + LLM relevance & clarification)
  3. Faithfulness check (``faithfulness_guardrail.check_faithfulness``)

Minimal usage (single-call function, like ``check_faithfulness``)
--------------------------------------------------------------
    from chatbot import ask_chatbot

    result = ask_chatbot(
        question="How do I connect to the VPN?",
        source_text=open("knowledge_base.txt", encoding="utf-8").read(),
        openrouter_api_key="sk-or-...",
        groq_api_key="gsk_...",
    )
    print(result.status)   # "ANSWERED" | "CLARIFICATION" | "BLOCKED" | "OUT_OF_CONTEXT" | ...
    print(result.reply)

Multi-turn usage (class API, like ``InputGuardrail``)
---------------------------------------------------
    from chatbot import VeritasChatbot, ChatbotSettings

    bot = VeritasChatbot(ChatbotSettings(
        source_text=open("knowledge_base.txt", encoding="utf-8").read(),
        openrouter_api_key="sk-or-...",
        groq_api_key="gsk_...",
    ))

    result = bot.ask([{"role": "user", "content": "How do I connect to the VPN?"}])
    print(result.reply)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

if __package__ in (None, ""):
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

from faithfulness_guardrail.rag_faithfulness_checker import (
    FaithfulnessResult,
    check_faithfulness,
)
from input_filtering.veritasrag_input_filter import (
    GuardrailResult,
    GuardrailSettings,
    InputGuardrail,
)

__version__ = "2.0.0"

ChatStatus = Literal[
    "ANSWERED",
    "CHITCHAT",
    "CLARIFICATION",
    "BLOCKED",
    "OUT_OF_CONTEXT",
    "NEEDS_REPHRASE",
]

# Fixed marker embedded into ANSWER_SYSTEM_PROMPT so the faithfulness checker
# recognizes abstention reliably.
NO_ANSWER_SENTENCE = "This information is not in the provided context."
_LEGACY_CLARIFY_KEY = "clarification"

_CHITCHAT_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|"
    r"thanks|thank you|bye|goodbye|how are you|what's up)\s*[!.?]*\s*$",
    re.I,
)
_YES_REPLY = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|ok|okay|correct|right|exactly|that'?s (right|correct)|yes please)\b[\s.!]*$",
    re.I,
)
_ALL_REPLY = re.compile(r"^\s*(all( of them)?|both|every one|everything)\b[\s.!]*$", re.I)
_PRONOUN_HINT = re.compile(r"\b(it|its|that|this|these|those|they|them|one|same)\b", re.I)


# =============================================================================
# 1. PROMPTS & SETTINGS DATACLASSES
# =============================================================================

DEFAULT_STANDALONE_PROMPT = """You rewrite a user's latest chat message as a standalone question.

Rules:
- Use the conversation to replace vague words like "it", "that", "this" or "the same" with what they refer to.
- If the message already stands on its own, return it unchanged.
- If it refers to something the conversation does not mention, return it unchanged. Do not guess.
- Return ONLY the question text. No quotes, no explanation. Do not answer it."""

DEFAULT_SECTION_ANSWERS_PROMPT = """You check a PASSAGE from a knowledge base against a QUESTION.
First write ONE short sentence saying what the passage says about the question (or that it says nothing about it).
A yes/no question counts as answered when the passage states a rule or policy that settles it.
Then on a new line write exactly VERDICT: YES (the passage answers it) or VERDICT: NO (it does not)."""

DEFAULT_DANGLING_PROMPT = """You check whether a chat message depends on something that was never named.

Reply YES if the message uses a vague reference such as "it", "that", "this", "they", "the same" or "one" for its main subject AND the conversation does not say what it refers to. Also reply YES for an action request whose subject is only a vague word (for example "Please reset it for me").
Reply NO only if the message names its subject, or the conversation clearly points to exactly ONE thing that could be meant.
If several things were mentioned or offered in the conversation and the message could mean any of them (for example "that one", "the other one", "what about that?"), reply YES.

Reply with exactly one word: YES or NO."""

DEFAULT_LOOSE_RELEVANCE_PROMPT = """A user asked a question but did not say what it is about (they used a word like "it" or "that"). You are given ONE passage from a knowledge base.

Reply YES if the passage contains the KIND of information the question asks for (for example a time period, a rule, a contact point, or a procedure), so that it could answer the question once the subject is known. Reply NO if the passage has no information of that kind. For example, if the question asks how to reset something and the passage only lists rules, reply NO.

Reply with exactly one word: YES or NO."""

DEFAULT_ANSWER_PROMPT = """You answer questions using ONLY the passages below.

Rules:
- State only facts that the passages state. Do not add steps, numbers, reasons, or advice that are not in them.
- Do not state what the passages do NOT say. Do not add guesses or negations about days, times, numbers or conditions the passages never mention. If the question asks about something the passages do not mention, give only the related facts the passages do state.
- Answer in one to three short sentences. Each sentence must name its subject explicitly (never start a sentence with "This", "It" or "That"). Stay close to the wording of the passages.
- If the passages do not directly answer the question, reply with exactly this sentence and nothing else: __NO_ANSWER__

Passages:
__PASSAGES__
"""


@dataclass
class ChatbotPrompts:
    """Prompt templates used across the chatbot pipeline."""

    standalone: str = DEFAULT_STANDALONE_PROMPT
    section_answers: str = DEFAULT_SECTION_ANSWERS_PROMPT
    dangling_reference: str = DEFAULT_DANGLING_PROMPT
    loose_relevance: str = DEFAULT_LOOSE_RELEVANCE_PROMPT
    answer: str = DEFAULT_ANSWER_PROMPT


@dataclass
class ChatbotSettings:
    """Runtime configuration for :class:`VeritasChatbot`."""

    # Knowledge base: pass raw text directly or a path to a UTF-8 text file.
    source_text: Optional[str] = None
    kb_path: Optional[str] = None

    # API credentials & endpoints (falls back to environment variables if None).
    openrouter_api_key: Optional[str] = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    groq_api_key: Optional[str] = None

    # Models
    answer_model: str = "openai/gpt-4o-mini"
    clarify_model: str = "openai/gpt-4o-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    faithfulness_model: str = "openai/gpt-oss-120b"

    # Retrieval & clarification limits
    candidate_sections: int = 6
    max_fallback_sections: int = 6
    max_clarify_attempts: int = 2

    # Pipeline switches
    abstain_without_evidence: bool = True
    verify_against_full_kb: bool = False
    enable_input_filtering: bool = True
    enable_faithfulness_check: bool = True
    fail_closed_on_faithfulness_error: bool = False

    # Retry & concurrency
    retry_attempts: int = 3
    retry_delay_seconds: float = 3.0
    max_workers: int = 4
    debug: bool = False

    # Domain label used in clarification evaluation prompts
    domain_description: str = "knowledge-base assistant"

    # Sub-component settings
    guardrail_settings: GuardrailSettings = field(
        default_factory=lambda: GuardrailSettings(
            enable_hf_models=False,
            enable_semantic_matcher=True,
            use_presidio=False,
            enable_audit_log=False,
        )
    )
    prompts: ChatbotPrompts = field(default_factory=ChatbotPrompts)

    def __post_init__(self) -> None:
        if self.candidate_sections < 1:
            raise ValueError("candidate_sections must be at least 1")
        if self.max_fallback_sections < 1:
            raise ValueError("max_fallback_sections must be at least 1")
        if self.max_clarify_attempts < 1:
            raise ValueError("max_clarify_attempts must be at least 1")
        if self.retry_attempts < 1:
            raise ValueError("retry_attempts must be at least 1")
        if self.retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must be >= 0")
        if self.max_workers < 1:
            raise ValueError("max_workers must be at least 1")


@dataclass
class ChatbotResult:
    """Structured output returned by :meth:`VeritasChatbot.ask`."""

    reply: str
    status: ChatStatus
    passed_input_filter: bool
    is_grounded: Optional[bool] = None
    sanitized_input: str = ""
    standalone_question: str = ""
    used_sections: List[str] = field(default_factory=list)
    clarification_state: Optional[Dict[str, Any]] = None
    input_result: Optional[GuardrailResult] = None
    faithfulness_result: Optional[FaithfulnessResult] = None


# =============================================================================
# 2. PURE TEXT / MESSAGE HELPERS
# =============================================================================

def is_chitchat(text: str) -> bool:
    return bool(_CHITCHAT_PATTERNS.match(text.strip()))


def _parse_json(text: str) -> Dict[str, Any]:
    """Extract the first JSON object from a model reply (tolerates ```json fences)."""
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object found in model reply")
    return json.loads(match.group(0))


def _plain_messages(messages: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    """Copy chat history keeping only role/content."""
    return [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in messages
        if m.get("role") in ("user", "assistant", "system") and "content" in m
    ]


def _history_snippet(messages: Sequence[Mapping[str, Any]], limit: int = 6) -> str:
    return "\n".join(
        f"{m['role']}: {m['content']}"
        for m in messages[-limit:]
        if m.get("role") in ("user", "assistant")
    )


def _split_sections(kb_text: str) -> List[Dict[str, str]]:
    """Split a knowledge base into ``[{"title": ..., "text": ...}]`` sections."""
    lines = kb_text.splitlines()
    sections: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for i, raw in enumerate(lines):
        line = raw.strip()
        is_heading = (
            i > 0
            and bool(line)
            and not lines[i - 1].strip()
            and i + 1 < len(lines)
            and bool(lines[i + 1].strip())
            and len(line) <= 60
            and not line.endswith((".", ",", ";", ":"))
        )
        if is_heading:
            current = {"title": line, "lines": []}
            sections.append(current)
        elif current is not None and line:
            current["lines"].append(line)

    result = [
        {"title": s["title"], "text": " ".join(s["lines"]).strip()}
        for s in sections
        if s["lines"]
    ]
    if result:
        return result

    for para in re.split(r"\n\s*\n", kb_text):
        para = " ".join(para.split())
        if para:
            words = para.split()
            title = " ".join(words[:6]) + ("..." if len(words) > 6 else "")
            result.append({"title": title, "text": para})
    return result or [{"title": "Knowledge base", "text": kb_text.strip()}]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def _verdict_is_yes(text: Optional[str]) -> bool:
    t = (text or "").strip().upper()
    if "VERDICT:" in t:
        t = t.split("VERDICT:")[-1].strip()
    return t.startswith("YES")


def _not_covered_message(sections: Sequence[Mapping[str, str]]) -> str:
    msg = "I couldn't find that in my knowledge base."
    titles = [s["title"] for s in sections]
    if titles:
        msg += " I can help with: " + ", ".join(titles) + "."
    return msg


def _give_up_message(sections: Sequence[Mapping[str, str]]) -> str:
    msg = (
        "I'm still not sure what you need. Could you rewrite your full "
        "question in one message with a bit more detail?"
    )
    titles = [s["title"] for s in sections]
    if titles:
        msg += " I can help with: " + ", ".join(titles) + "."
    return msg


def _build_clarification_question(options: Sequence[Mapping[str, str]], attempts: int) -> str:
    labels = [o["label"] for o in options]
    if len(labels) == 1:
        joined = labels[0]
    elif len(labels) == 2:
        joined = f"{labels[0]} or {labels[1]}"
    else:
        joined = ", ".join(labels[:-1]) + f", or {labels[-1]}"

    if attempts <= 1:
        return f"To make sure I give you the right answer, are you asking about {joined}?"
    return f"I want to be sure I help with the right thing. Are you asking about {joined}?"


# =============================================================================
# 3. MAIN REUSABLE CHATBOT CLASS
# =============================================================================

class VeritasChatbot:
    """Reusable RAG chatbot pipeline with input filtering and faithfulness checking."""

    def __init__(self, settings: Optional[ChatbotSettings] = None) -> None:
        self.settings = settings or ChatbotSettings()
        self._client: Optional[OpenAI] = None
        self._guardrail: Optional[InputGuardrail] = None
        self._embedder: Any = None
        self._section_cache: Dict[str, Any] = {"key": None, "sections": [], "vecs": None}

    def _debug(self, label: str, value: Any = "") -> None:
        if self.settings.debug:
            print(f"[VERITAS DEBUG] {label}: {value}")

    def _get_client(self) -> OpenAI:
        if self._client is None:
            load_dotenv()
            api_key = self.settings.openrouter_api_key or os.getenv("OPENROUTER_API_KEY", "")
            if not api_key:
                raise ValueError(
                    "OpenRouter API key is required. "
                    "Pass openrouter_api_key in ChatbotSettings or set OPENROUTER_API_KEY."
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.settings.openrouter_base_url,
            )
        return self._client

    def _get_guardrail(self) -> InputGuardrail:
        if self._guardrail is None:
            self._guardrail = InputGuardrail(self.settings.guardrail_settings)
        return self._guardrail

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            self._embedder = HuggingFaceEmbeddings(model_name=self.settings.embedding_model)
        return self._embedder

    def _chat_create(self, **kwargs: Any) -> Any:
        client = self._get_client()
        last_error: Optional[Exception] = None
        for attempt in range(self.settings.retry_attempts):
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.settings.retry_attempts - 1:
                    time.sleep(self.settings.retry_delay_seconds * (attempt + 1))
        assert last_error is not None
        raise last_error

    def _resolve_source_text(self, source_text: Optional[str]) -> str:
        if source_text is not None:
            return source_text
        if self.settings.source_text is not None:
            return self.settings.source_text
        if self.settings.kb_path:
            try:
                return Path(self.settings.kb_path).read_text(encoding="utf-8")
            except FileNotFoundError:
                return ""
        return ""

    def _get_sections(self, kb_text: str) -> Tuple[List[Dict[str, str]], Any]:
        key = hashlib.md5(kb_text.encode("utf-8")).hexdigest()
        if self._section_cache["key"] != key:
            sections = _split_sections(kb_text)
            vecs = None
            try:
                vecs = self._get_embedder().embed_documents(
                    [f"{s['title']}. {s['text']}" for s in sections]
                )
            except Exception as e:
                self._debug("section embedding error", e)
            self._section_cache.update(key=key, sections=sections, vecs=vecs)
        return self._section_cache["sections"], self._section_cache["vecs"]

    def _rank_sections(
        self, sections: List[Dict[str, str]], vecs: Any, query: str, top_n: int
    ) -> List[Dict[str, str]]:
        try:
            if vecs is None:
                raise ValueError("no section embeddings")
            qv = self._get_embedder().embed_query(query)
            scored = sorted(((_cosine(qv, v), i) for i, v in enumerate(vecs)), reverse=True)
            return [sections[i] for _, i in scored[:top_n]]
        except Exception as e:
            self._debug("section ranking error", e)
            return sections[: self.settings.max_fallback_sections]

    def _standalone_question(
        self, history_messages: Sequence[Mapping[str, Any]], question: str
    ) -> str:
        try:
            response = self._chat_create(
                model=self.settings.clarify_model,
                messages=[
                    {"role": "system", "content": self.settings.prompts.standalone},
                    {
                        "role": "user",
                        "content": (
                            f"Conversation so far:\n{_history_snippet(history_messages[:-1])}\n\n"
                            f"Latest message: {question}"
                        ),
                    },
                ],
                temperature=0.0,
            )
            rewritten = (response.choices[0].message.content or "").strip().strip('"').strip()
            return rewritten or question
        except Exception as e:
            self._debug("standalone-question rewrite error", e)
            return question

    def _section_answers(self, section: Mapping[str, str], question: str) -> bool:
        try:
            response = self._chat_create(
                model=self.settings.clarify_model,
                messages=[
                    {"role": "system", "content": self.settings.prompts.section_answers},
                    {
                        "role": "user",
                        "content": (
                            f"PASSAGE ({section['title']}):\n{section['text']}\n\n"
                            f"QUESTION: {question}"
                        ),
                    },
                ],
                temperature=0.0,
            )
            return _verdict_is_yes(response.choices[0].message.content)
        except Exception as e:
            self._debug("section check error", e)
            return False

    def _section_relevant(self, section: Mapping[str, str], question: str) -> bool:
        try:
            response = self._chat_create(
                model=self.settings.clarify_model,
                messages=[
                    {"role": "system", "content": self.settings.prompts.loose_relevance},
                    {
                        "role": "user",
                        "content": (
                            f"PASSAGE ({section['title']}):\n{section['text']}\n\n"
                            f"QUESTION: {question}"
                        ),
                    },
                ],
                temperature=0.0,
            )
            return (response.choices[0].message.content or "").strip().upper().startswith("YES")
        except Exception as e:
            self._debug("loose section check error", e)
            return False

    def _find_supporting_sections(
        self, sections: List[Dict[str, str]], vecs: Any, query: str
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        ranked = self._rank_sections(sections, vecs, query, self.settings.candidate_sections)
        self._debug("top matching sections", [s["title"] for s in ranked])

        workers = min(self.settings.max_workers, max(1, len(ranked)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            flags = list(pool.map(lambda s: self._section_answers(s, query), ranked))

        for s, ok in zip(ranked, flags):
            self._debug(f"does section answer it? {s['title']}", ok)
        supporting = [s for s, ok in zip(ranked, flags) if ok]
        return supporting, ranked

    def _find_related_sections(
        self, sections: List[Dict[str, str]], vecs: Any, query: str
    ) -> List[Dict[str, str]]:
        ranked = self._rank_sections(sections, vecs, query, self.settings.candidate_sections)
        workers = min(self.settings.max_workers, max(1, len(ranked)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            flags = list(pool.map(lambda s: self._section_relevant(s, query), ranked))
        for s, ok in zip(ranked, flags):
            self._debug(f"could this section be what the user means? {s['title']}", ok)
        return [s for s, ok in zip(ranked, flags) if ok]

    def _has_dangling_reference(
        self, history_messages: Sequence[Mapping[str, Any]], question: str
    ) -> bool:
        if not _PRONOUN_HINT.search(question):
            return False
        try:
            response = self._chat_create(
                model=self.settings.clarify_model,
                messages=[
                    {"role": "system", "content": self.settings.prompts.dangling_reference},
                    {
                        "role": "user",
                        "content": (
                            f"Conversation so far:\n{_history_snippet(history_messages[:-1])}\n\n"
                            f"Latest message: {question}"
                        ),
                    },
                ],
                temperature=0.0,
            )
            return (response.choices[0].message.content or "").strip().upper().startswith("YES")
        except Exception as e:
            self._debug("dangling-reference check error", e)
            return False

    def _generate_answer(self, question: str, passages_text: str) -> str:
        system = (
            self.settings.prompts.answer
            .replace("__NO_ANSWER__", NO_ANSWER_SENTENCE)
            .replace("__PASSAGES__", passages_text)
        )
        response = self._chat_create(
            model=self.settings.answer_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip()

    def _evaluate_clarification_reply(
        self,
        pending: Mapping[str, Any],
        reply: str,
        history_messages: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        titles = [o["label"] for o in pending.get("options", [])]
        options_text = "\n".join(f"- {t}" for t in titles) or "(none recorded)"

        prompt = f"""You are checking a user's reply to a clarifying question asked by a {self.settings.domain_description}.

Conversation so far:
{_history_snippet(history_messages)}

The user's original question: {pending['original_question']}
The chatbot's clarifying question: {pending['clarifying_question']}
The options the chatbot offered:
{options_text}
The user's reply: {reply}

Decide which ONE outcome applies:
- RESOLVED: the reply answers the clarifying question well enough that the original question can now be answered. This includes picking one of the options, picking several or all of them, or naming a different specific subject.
- STILL_UNCLEAR: the reply is vague, partial, "I don't know", or otherwise does not answer the clarifying question, so the original question still cannot be answered.
- NEW_QUESTION: the reply ignores the clarifying question and is a new, different question.

Return JSON only:
{{
  "outcome": "RESOLVED" or "STILL_UNCLEAR" or "NEW_QUESTION",
  "chosen": [exact option names from the list above that the user picked, or an empty list],
  "resolved_question": string or null
}}

Rules:
- For RESOLVED, resolved_question must be ONE complete standalone question that combines the original question and the user's reply, understandable without the conversation. If the user chose several or all options, the question must cover all of them. Do not answer it.
- If the user names a specific subject that is NOT in the list of options, that is RESOLVED with "chosen" set to an empty list, even if the chatbot may not cover that subject.
- If only ONE option was offered, the chatbot was asking the user to confirm it. A reply like "yes", "yeah", "correct" or "that one" means RESOLVED with that option in "chosen". A reply like "no" or "not that" means STILL_UNCLEAR.
- "chosen" may only contain option names copied exactly from the list. If the user named something not in the list, use an empty list.
- Otherwise set resolved_question to null.
"""
        response = self._chat_create(
            model=self.settings.clarify_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        data = _parse_json(response.choices[0].message.content or "{}")

        offered = {t.lower(): t for t in titles}
        chosen: List[str] = []
        for c in data.get("chosen", []) or []:
            t = offered.get(str(c).strip().lower())
            if t and t not in chosen:
                chosen.append(t)
        data["chosen"] = chosen
        return data

    @staticmethod
    def _find_pending_clarification(
        messages: Sequence[Mapping[str, Any]],
        user_idx: int,
        explicit_state: Optional[Mapping[str, Any]],
    ) -> Optional[Mapping[str, Any]]:
        if explicit_state is not None:
            if (
                user_idx >= 1
                and messages[user_idx - 1].get("role") == "assistant"
                and explicit_state.get("clarifying_question") == messages[user_idx - 1].get("content")
            ):
                return explicit_state
            return None

        # Read-only fallback for callers using the legacy message-embedded state.
        if user_idx >= 2:
            prev_assistant = messages[user_idx - 1]
            prev_user = messages[user_idx - 2]
            if prev_assistant.get("role") == "assistant" and prev_user.get("role") == "user":
                state = prev_user.get(_LEGACY_CLARIFY_KEY)
                if state and state.get("clarifying_question") == prev_assistant.get("content"):
                    return state
        return None

    def ask(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        source_text: Optional[str] = None,
        clarification_state: Optional[Mapping[str, Any]] = None,
    ) -> ChatbotResult:
        """Run one chatbot turn without mutating the caller's ``messages``."""
        user_idx = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
            None,
        )
        if user_idx is None:
            raise ValueError("messages must contain at least one message with role='user'.")

        raw_user_text = str(messages[user_idx].get("content", ""))

        # 1. Input filtering
        input_result: Optional[GuardrailResult] = None
        sanitized_text = raw_user_text
        if self.settings.enable_input_filtering:
            input_result = self._get_guardrail().check(raw_user_text)
            if input_result.decision == "BLOCKED":
                return ChatbotResult(
                    reply=f"Request blocked: {input_result.reason}",
                    status="BLOCKED",
                    passed_input_filter=False,
                    sanitized_input=input_result.sanitized_input,
                    input_result=input_result,
                )
            sanitized_text = input_result.sanitized_input

        # Build a non-mutating copy of messages with sanitized latest user content.
        safe_messages = _plain_messages(messages[: user_idx + 1])
        safe_messages[-1]["content"] = sanitized_text

        kb_text = self._resolve_source_text(source_text)

        # 2. Chit-chat or empty knowledge base
        if not kb_text.strip() or is_chitchat(sanitized_text):
            response = self._chat_create(
                model=self.settings.answer_model,
                messages=safe_messages,
            )
            reply = (response.choices[0].message.content or "").strip()
            return ChatbotResult(
                reply=reply,
                status="CHITCHAT",
                passed_input_filter=True,
                sanitized_input=sanitized_text,
                standalone_question=sanitized_text,
                input_result=input_result,
            )

        sections, vecs = self._get_sections(kb_text)

        # 3. Handle pending clarification reply if any
        standalone = sanitized_text
        context_sections: Optional[List[Dict[str, str]]] = None
        resolved_reply = False
        pending = self._find_pending_clarification(messages, user_idx, clarification_state)
        self._debug("waiting for a clarification reply?", "yes" if pending else "no")

        if pending:
            try:
                evaluation = self._evaluate_clarification_reply(pending, sanitized_text, safe_messages)
                outcome = str(evaluation.get("outcome", "")).upper()
            except Exception as e:
                self._debug("clarification reply check error", e)
                evaluation = {
                    "outcome": "RESOLVED",
                    "resolved_question": f"{pending['original_question']} ({sanitized_text})",
                    "chosen": [],
                }
                outcome = "RESOLVED"

            resolved = (evaluation.get("resolved_question") or "").strip()
            chosen = evaluation.get("chosen", [])
            if outcome == "RESOLVED" and not chosen and pending.get("options"):
                offered = [o["label"] for o in pending["options"]]
                reply_text = sanitized_text.strip()
                if len(offered) == 1 and _YES_REPLY.match(reply_text):
                    chosen = offered
                elif _ALL_REPLY.match(reply_text):
                    chosen = offered
                if chosen:
                    resolved = resolved or pending["original_question"]

            self._debug("reply outcome", f"{outcome} | resolved: {resolved!r} | chosen: {chosen}")

            if outcome == "RESOLVED" and resolved:
                standalone = resolved
                resolved_reply = True
                if chosen:
                    context_sections = [s for s in sections if s["title"] in chosen]
                    standalone = (
                        f"{pending['original_question']} "
                        f"(The user confirmed they mean: {', '.join(chosen)}. "
                        f'User\'s reply: "{sanitized_text}")'
                    )
            elif outcome == "STILL_UNCLEAR":
                if (
                    pending["attempts"] >= self.settings.max_clarify_attempts
                    or len(pending.get("options", [])) <= 1
                ):
                    return ChatbotResult(
                        reply=_give_up_message(sections),
                        status="NEEDS_REPHRASE",
                        passed_input_filter=True,
                        sanitized_input=sanitized_text,
                        standalone_question=pending["original_question"],
                        input_result=input_result,
                    )
                next_attempts = pending["attempts"] + 1
                clarify_text = _build_clarification_question(pending["options"], next_attempts)
                next_state = {
                    "original_question": pending["original_question"],
                    "clarifying_question": clarify_text,
                    "options": pending["options"],
                    "attempts": next_attempts,
                }
                return ChatbotResult(
                    reply=clarify_text,
                    status="CLARIFICATION",
                    passed_input_filter=True,
                    sanitized_input=sanitized_text,
                    standalone_question=pending["original_question"],
                    clarification_state=next_state,
                    input_result=input_result,
                )

        # 4. Grounding retrieval & ambiguity checks
        ranked: List[Dict[str, str]] = []
        if not context_sections:
            if not resolved_reply and user_idx > 0:
                standalone = self._standalone_question(safe_messages, sanitized_text)
            self._debug("standalone question", standalone)

            if not resolved_reply and self._has_dangling_reference(safe_messages, sanitized_text):
                standalone = sanitized_text
                related = self._find_related_sections(sections, vecs, standalone)
                if related:
                    options = [{"label": s["title"]} for s in related]
                    clarify_text = _build_clarification_question(options, 1)
                    return ChatbotResult(
                        reply=clarify_text,
                        status="CLARIFICATION",
                        passed_input_filter=True,
                        sanitized_input=sanitized_text,
                        standalone_question=standalone,
                        clarification_state={
                            "original_question": standalone,
                            "clarifying_question": clarify_text,
                            "options": options,
                            "attempts": 1,
                        },
                        input_result=input_result,
                    )

            supporting, ranked = self._find_supporting_sections(sections, vecs, standalone)
            self._debug("supporting sections", [s["title"] for s in supporting])

            if len(supporting) >= 2 and not resolved_reply:
                options = [{"label": s["title"]} for s in supporting]
                clarify_text = _build_clarification_question(options, 1)
                return ChatbotResult(
                    reply=clarify_text,
                    status="CLARIFICATION",
                    passed_input_filter=True,
                    sanitized_input=sanitized_text,
                    standalone_question=standalone,
                    clarification_state={
                        "original_question": standalone,
                        "clarifying_question": clarify_text,
                        "options": options,
                        "attempts": 1,
                    },
                    input_result=input_result,
                )

            context_sections = supporting

        # 5. Generate answer from selected section(s)
        if context_sections:
            passages_text = "\n\n".join(f"{s['title']}\n{s['text']}" for s in context_sections)
        elif not self.settings.abstain_without_evidence:
            context_sections = ranked[:2]
            passages_text = "\n\n".join(f"{s['title']}\n{s['text']}" for s in context_sections)
        else:
            passages_text = ""

        used_titles = [s["title"] for s in (context_sections or [])]

        if not passages_text:
            self._debug("no supporting section", "abstained without evidence")
            return ChatbotResult(
                reply=_not_covered_message(sections),
                status="OUT_OF_CONTEXT",
                passed_input_filter=True,
                is_grounded=False,
                sanitized_input=sanitized_text,
                standalone_question=standalone,
                used_sections=used_titles,
                input_result=input_result,
            )

        raw_answer = self._generate_answer(standalone, passages_text)
        check_source = kb_text if self.settings.verify_against_full_kb else passages_text
        self._debug("answer sent to faithfulness checker", raw_answer)

        # 6. Faithfulness check
        if not self.settings.enable_faithfulness_check:
            return ChatbotResult(
                reply=raw_answer,
                status="ANSWERED",
                passed_input_filter=True,
                sanitized_input=sanitized_text,
                standalone_question=standalone,
                used_sections=used_titles,
                input_result=input_result,
            )

        try:
            load_dotenv()
            groq_key = self.settings.groq_api_key or os.getenv("GROQ_API_KEY", "")
            faith_result = check_faithfulness(
                answer=raw_answer,
                source_text=check_source,
                api_key=groq_key,
                question=standalone,
                model=self.settings.faithfulness_model,
            )
        except Exception as e:
            self._debug("faithfulness check error", e)
            if self.settings.fail_closed_on_faithfulness_error or raw_answer == NO_ANSWER_SENTENCE:
                return ChatbotResult(
                    reply=_not_covered_message(sections),
                    status="OUT_OF_CONTEXT",
                    passed_input_filter=True,
                    is_grounded=False,
                    sanitized_input=sanitized_text,
                    standalone_question=standalone,
                    used_sections=used_titles,
                    input_result=input_result,
                )
            return ChatbotResult(
                reply=raw_answer,
                status="ANSWERED",
                passed_input_filter=True,
                sanitized_input=sanitized_text,
                standalone_question=standalone,
                used_sections=used_titles,
                input_result=input_result,
            )

        self._debug("faithfulness verdict", faith_result.verdict)
        if faith_result.verdict == "OUT OF CONTEXT":
            return ChatbotResult(
                reply=_not_covered_message(sections),
                status="OUT_OF_CONTEXT",
                passed_input_filter=True,
                is_grounded=False,
                sanitized_input=sanitized_text,
                standalone_question=standalone,
                used_sections=used_titles,
                input_result=input_result,
                faithfulness_result=faith_result,
            )

        return ChatbotResult(
            reply=faith_result.final_answer,
            status="ANSWERED",
            passed_input_filter=True,
            is_grounded=faith_result.is_grounded,
            sanitized_input=sanitized_text,
            standalone_question=standalone,
            used_sections=used_titles,
            input_result=input_result,
            faithfulness_result=faith_result,
        )


# =============================================================================
# 4. CONVENIENCE / LEGACY CALLABLE API
# =============================================================================

_DEFAULT_BOT: Optional[VeritasChatbot] = None


def _build_default_settings() -> ChatbotSettings:
    """Build defaults, loading ``chatbot.customize`` if present in this package."""
    try:
        from .customize import prompts as cp
        from .customize import settings as cs

        return ChatbotSettings(
            kb_path=cs.KB_PATH,
            answer_model=cs.ANSWER_MODEL,
            clarify_model=cs.CLARIFY_MODEL,
            embedding_model=cs.EMBEDDING_MODEL,
            candidate_sections=cs.CANDIDATE_SECTIONS,
            max_fallback_sections=cs.MAX_FALLBACK_SECTIONS,
            max_clarify_attempts=cs.MAX_CLARIFY_ATTEMPTS,
            abstain_without_evidence=cs.ABSTAIN_WITHOUT_EVIDENCE,
            verify_against_full_kb=cs.VERIFY_AGAINST_FULL_KB,
            retry_attempts=cs.RETRY_ATTEMPTS,
            retry_delay_seconds=cs.RETRY_DELAY_SECONDS,
            debug=cs.DEBUG,
            domain_description="company IT-helpdesk chatbot",
            guardrail_settings=GuardrailSettings(
                enable_hf_models=cs.GUARDRAIL_ENABLE_HF_MODELS,
                enable_semantic_matcher=cs.GUARDRAIL_ENABLE_SEMANTIC_MATCHER,
                use_presidio=cs.GUARDRAIL_USE_PRESIDIO,
                enable_audit_log=cs.GUARDRAIL_ENABLE_AUDIT_LOG,
            ),
            prompts=ChatbotPrompts(
                standalone=cp.STANDALONE_SYSTEM_PROMPT,
                section_answers=cp.SECTION_ANSWERS_SYSTEM_PROMPT,
                dangling_reference=cp.DANGLING_SYSTEM_PROMPT,
                loose_relevance=cp.LOOSE_RELEVANCE_SYSTEM_PROMPT,
                answer=cp.ANSWER_SYSTEM_PROMPT,
            ),
        )
    except ImportError:
        return ChatbotSettings()


def ask_chatbot(
    question: str,
    source_text: Optional[str] = None,
    *,
    kb_path: Optional[str] = None,
    openrouter_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
    history: Optional[Sequence[Mapping[str, Any]]] = None,
    clarification_state: Optional[Mapping[str, Any]] = None,
    settings: Optional[ChatbotSettings] = None,
) -> ChatbotResult:
    """Single-call library entry point (mirrors ``check_faithfulness``)."""
    if settings is None:
        cfg = ChatbotSettings(
            source_text=source_text,
            kb_path=kb_path,
            openrouter_api_key=openrouter_api_key,
            groq_api_key=groq_api_key,
        )
    else:
        overrides: Dict[str, Any] = {}
        if source_text is not None:
            overrides["source_text"] = source_text
        if kb_path is not None:
            overrides["kb_path"] = kb_path
        if openrouter_api_key is not None:
            overrides["openrouter_api_key"] = openrouter_api_key
        if groq_api_key is not None:
            overrides["groq_api_key"] = groq_api_key
        cfg = replace(settings, **overrides) if overrides else settings

    bot = VeritasChatbot(cfg)
    messages = list(history or []) + [{"role": "user", "content": question}]
    return bot.ask(
        messages,
        source_text=source_text,
        clarification_state=clarification_state,
    )


def get_ai_response(
    messages: Sequence[Dict[str, Any]],
    *,
    source_text: Optional[str] = None,
) -> str:
    """Simple string-returning wrapper kept for backwards compatibility."""
    global _DEFAULT_BOT
    if _DEFAULT_BOT is None:
        _DEFAULT_BOT = VeritasChatbot(_build_default_settings())

    result = _DEFAULT_BOT.ask(messages, source_text=source_text)

    # Preserve legacy message-embedded clarification tracking if caller expects it.
    if result.clarification_state is not None:
        user_idx = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
            None,
        )
        if user_idx is not None:
            messages[user_idx][_LEGACY_CLARIFY_KEY] = result.clarification_state

    return result.reply


# =============================================================================
# 5. COMMAND-LINE ENTRY POINT
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="Run the VeritasRAG chatbot library.")
    parser.add_argument("question", help="User question to send to the chatbot")
    parser.add_argument("--kb", dest="kb_path", default=None, help="Path to a knowledge-base text file")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output")
    args = parser.parse_args()

    result = ask_chatbot(args.question, kb_path=args.kb_path)
    if args.json:
        print(json.dumps({
            "status": result.status,
            "reply": result.reply,
            "passed_input_filter": result.passed_input_filter,
            "is_grounded": result.is_grounded,
            "used_sections": result.used_sections,
        }, indent=2))
    else:
        print(f"[{result.status}] {result.reply}")
    return 2 if result.status == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
