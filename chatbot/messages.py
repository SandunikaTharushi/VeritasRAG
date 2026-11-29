"""Small helpers: fixed messages, chit-chat check, JSON parsing, chat-history copies."""
import json
import re

CHITCHAT_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|"
    r"thanks|thank you|bye|goodbye|how are you|what's up)\s*[!.?]*\s*$",
    re.I,
)

YES_REPLY = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|ok|okay|correct|right|exactly|that'?s (right|correct)|yes please)\b[\s.!]*$",
    re.I,
)
ALL_REPLY = re.compile(r"^\s*(all( of them)?|both|every one|everything)\b[\s.!]*$", re.I)


def is_chitchat(text: str) -> bool:
    return bool(CHITCHAT_PATTERNS.match(text.strip()))


def not_covered_message(sections) -> str:
    """Shown when the faithfulness checker says OUT OF CONTEXT."""
    msg = "I couldn't find that in my knowledge base."
    titles = [s["title"] for s in sections]
    if titles:
        msg += " I can help with: " + ", ".join(titles) + "."
    return msg


def give_up_message(sections) -> str:
    msg = (
        "I'm still not sure what you need. Could you rewrite your full "
        "question in one message with a bit more detail?"
    )
    titles = [s["title"] for s in sections]
    if titles:
        msg += " I can help with: " + ", ".join(titles) + "."
    return msg


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences)."""
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object found in model reply")
    return json.loads(match.group(0))


def plain_messages(messages):
    """Copy of the chat history with ONLY role/content (drops our extra keys)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def history_snippet(history_messages, limit: int = 6) -> str:
    return "\n".join(
        f"{m['role']}: {m['content']}"
        for m in history_messages[-limit:]
        if m.get("role") in ("user", "assistant")
    )
