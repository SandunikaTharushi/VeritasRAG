"""Yes/no checks on KB sections, the vague-word check, and answer writing."""
import re
from concurrent.futures import ThreadPoolExecutor

from .clients import chat_create
from .config import (
    ANSWER_MODEL,
    CANDIDATE_SECTIONS,
    CLARIFY_MODEL,
    NO_ANSWER_SENTENCE,
    debug,
)
from .knowledge_base import rank_sections
from .messages import history_snippet
from .prompts import (
    ANSWER_SYSTEM_PROMPT,
    DANGLING_SYSTEM_PROMPT,
    LOOSE_RELEVANCE_SYSTEM_PROMPT,
    SECTION_ANSWERS_SYSTEM_PROMPT,
    STANDALONE_SYSTEM_PROMPT,
)

PRONOUN_HINT = re.compile(r"\b(it|its|that|this|these|those|they|them|one|same)\b", re.I)


def standalone_question(history_messages, question: str) -> str:
    """Rewrite a follow-up like 'and how long does it take?' as a full question."""
    try:
        response = chat_create(
            model=CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": STANDALONE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Conversation so far:\n{history_snippet(history_messages[:-1])}\n\n"
                        f"Latest message: {question}"
                    ),
                },
            ],
            temperature=0.0,
        )
        rewritten = (response.choices[0].message.content or "").strip().strip('"').strip()
        return rewritten or question
    except Exception as e:
        print(f"Standalone-question rewrite error: {e}")
        return question


def _verdict_is_yes(text) -> bool:
    """Read 'VERDICT: YES/NO' at the end of the reply (a plain YES/NO also works)."""
    t = (text or "").strip().upper()
    if "VERDICT:" in t:
        t = t.split("VERDICT:")[-1].strip()
    return t.startswith("YES")


def section_answers(section, question: str) -> bool:
    """Focused check: does THIS one section answer the question?"""
    try:
        response = chat_create(
            model=CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": SECTION_ANSWERS_SYSTEM_PROMPT},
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
        print(f"Section check error: {e}")
        return False  # safe direction: never offer an option we couldn't verify


def find_supporting_sections(sections, vecs, query: str):
    """
    Returns (supporting, ranked).
      ranked     = the top sections matched to the query.
      supporting = the ones that really answer it (checked in parallel).
    """
    ranked = rank_sections(sections, vecs, query, CANDIDATE_SECTIONS)
    debug("top matching sections", [s["title"] for s in ranked])

    with ThreadPoolExecutor(max_workers=1) as pool:
        flags = list(pool.map(lambda s: section_answers(s, query), ranked))

    for s, ok in zip(ranked, flags):
        debug(f"does section answer it? {s['title']}", ok)
    supporting = [s for s, ok in zip(ranked, flags) if ok]
    return supporting, ranked


def has_dangling_reference(history_messages, question: str) -> bool:
    """Does the question depend on a vague word ('it', 'that') the chat never explains?"""
    if not PRONOUN_HINT.search(question):
        return False
    try:
        response = chat_create(
            model=CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": DANGLING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Conversation so far:\n{history_snippet(history_messages[:-1])}\n\n"
                        f"Latest message: {question}"
                    ),
                },
            ],
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip().upper().startswith("YES")
    except Exception as e:
        print(f"Dangling-reference check error: {e}")
        return False  # fail-open: carry on with the normal flow


def section_relevant(section, question: str) -> bool:
    """Loose check: does this section hold the KIND of information the question asks for?"""
    try:
        response = chat_create(
            model=CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": LOOSE_RELEVANCE_SYSTEM_PROMPT},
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
        print(f"Loose section check error: {e}")
        return False


def find_related_sections(sections, vecs, query: str):
    """For vague questions: the sections that could be what the user means."""
    ranked = rank_sections(sections, vecs, query, CANDIDATE_SECTIONS)
    with ThreadPoolExecutor(max_workers=1) as pool:
        flags = list(pool.map(lambda s: section_relevant(s, query), ranked))
    for s, ok in zip(ranked, flags):
        debug(f"could this section be what the user means? {s['title']}", ok)
    return [s for s, ok in zip(ranked, flags) if ok]


def generate_answer(question: str, passages_text: str) -> str:
    system = (
        ANSWER_SYSTEM_PROMPT
        .replace("__NO_ANSWER__", NO_ANSWER_SENTENCE)
        .replace("__PASSAGES__", passages_text)
    )
    response = chat_create(
        model=ANSWER_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
    )
    return (response.choices[0].message.content or "").strip()
