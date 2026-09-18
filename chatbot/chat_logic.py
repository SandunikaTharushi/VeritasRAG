import os
import re
from dotenv import load_dotenv
from openai import OpenAI

from input_filtering.veritasrag_input_filter import InputGuardrail, GuardrailSettings
from faithfulness_guardrail.rag_faithfulness_checker import check_faithfulness

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

_guardrail = InputGuardrail(
    GuardrailSettings(
        enable_hf_models=False,
        enable_semantic_matcher=True,
        use_presidio=False,
        enable_audit_log=False,
    )
)

_KB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "knowledge_base", "sample_kb.txt")
)

_CHITCHAT_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|"
    r"thanks|thank you|bye|goodbye|how are you|what's up)\s*[!.?]*\s*$",
    re.I,
)


def _is_chitchat(text: str) -> bool:
    return bool(_CHITCHAT_PATTERNS.match(text.strip()))


def _load_knowledge_base() -> str:
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


_CLARIFY_MODEL = "openai/gpt-4o-mini"

_AMBIGUITY_SYSTEM_PROMPT = """You are a pre-answer check for a company IT-helpdesk chatbot.
Your ONLY job is to decide whether the user's latest message can be answered
directly, or whether it is ambiguous / underspecified and needs a clarifying
question first. You do not answer the question yourself.

Ask for clarification when:
- The message uses a pronoun or reference ("it", "that", "this one", "the same") \
with no clear antecedent anywhere in the conversation history.
- The message could reasonably map to more than one distinct topic or procedure \
in the knowledge base (e.g. "reset my login" could mean a system login, a VPN \
login, or a password), and the conversation history does not already make clear \
which one is meant.
- The message is an actionable request (e.g. approve / order / reset / extend \
something) but omits the specific subject needed to act on it.

Do NOT ask for clarification when:
- The message has only one reasonable interpretation.
- The conversation history already establishes which topic or subject is meant \
(including the user's most recent reply to an earlier clarifying question — treat \
that reply as resolving the ambiguity).
- The message spans multiple knowledge-base topics but can be fully answered by \
summarizing or listing all of them (e.g. "what are the policies I need to follow?").
- The message is unrelated to the knowledge base entirely. That is handled by a \
separate fallback step, not by asking for clarification.

Knowledge base content available to the chatbot:
{kb_text}

If clarification is needed, reply with ONLY the clarifying question you would ask \
the user — one or two sentences, naming the plausible options where you can. \
If clarification is NOT needed, reply with exactly the single word: NOT_AMBIGUOUS
"""


def _check_for_ambiguity(question: str, history_messages, kb_text: str, client) -> str | None:
    """
    Decide whether the user's latest message is ambiguous or underspecified
    given the conversation so far and the knowledge base. Returns a clarifying
    question (str) if one should be asked, or None if the request can proceed
    to normal KB-grounded generation.
    """
    history_snippet = "\n".join(
        f"{m['role']}: {m['content']}"
        for m in history_messages[-6:]
        if m.get("role") in ("user", "assistant")
    )

    response = client.chat.completions.create(
        model=_CLARIFY_MODEL,
        messages=[
            {
                "role": "system",
                "content": _AMBIGUITY_SYSTEM_PROMPT.format(kb_text=kb_text),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation so far:\n{history_snippet}\n\n"
                    f"User's latest message:\n{question}"
                ),
            },
        ],
        temperature=0.0,
    )
    reply = (response.choices[0].message.content or "").strip()

    if reply.rstrip(".").upper() == "NOT_AMBIGUOUS":
        return None
    return reply


def get_ai_response(messages):
    user_idx = next((i for i in range(len(messages) - 1, -1, -1)
                      if messages[i].get("role") == "user"), None)
    if user_idx is None:
        return "No user message found."

    # 1. Input filtering (already working)
    input_result = _guardrail.check(messages[user_idx].get("content", ""))
    if input_result.decision == "BLOCKED":
        return f"Request blocked: {input_result.reason}"
    messages[user_idx]["content"] = input_result.sanitized_input

    source_text = _load_knowledge_base()
    is_chitchat = _is_chitchat(messages[user_idx]["content"])

    # 2. Ambiguity / clarification check — runs BEFORE retrieval or generation.
    #    This is the missing third branch: the pipeline only ever produces
    #    a grounded answer or the OUT_OF_CONTEXT fallback, so an ambiguous query
    #    either gets guessed at (if it happens to retrieve a KB chunk) or falls
    #    into the generic "I don't have reliable information" message (if it
    #    doesn't). Neither of those is "ask the user what they mean".
    if source_text.strip() and not is_chitchat:
        try:
            clarifying_question = _check_for_ambiguity(
                question=messages[user_idx]["content"],
                history_messages=messages[: user_idx + 1],
                kb_text=source_text,
                client=client,
            )
        except Exception as e:
            print(f"Ambiguity check error: {e}")
            clarifying_question = None  # fail-open: fall through to normal answering

        if clarifying_question:
            return clarifying_question

    # 3. Inject KB content ONLY for real questions — chit-chat gets no
    #    restrictive system prompt, so the model can respond naturally.
    if source_text.strip() and not is_chitchat:
        context_message = {
            "role": "system",
            "content": (
                "Answer the user's question using the information in the context "
                "below. You may combine or reasonably infer from multiple facts "
                "stated in the context — you don't need an exact literal match. "
                "Only say you don't have the information if the context genuinely "
                "doesn't address the topic at all. Do not use outside knowledge "
                "beyond what's in the context.\n\n"
                f"Context:\n{source_text}"
            ),
        }
        messages_for_model = [context_message] + messages
    else:
        messages_for_model = messages

    # 4. Get the model's response
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=messages_for_model,
    )
    raw_answer = response.choices[0].message.content

    # 5. Output faithfulness check — skip for chit-chat/greetings and when there's no KB yet
    if not source_text.strip() or is_chitchat:
        return raw_answer

    try:
        faith_result = check_faithfulness(
            answer=raw_answer,
            source_text=source_text,
            api_key=os.getenv("GROQ_API_KEY"),
            question=messages[user_idx]["content"],
        )
    except Exception as e:
        print(f"Faithfulness check error: {e}")
        return raw_answer  # fail-open for now — decide as a team if this should fail-closed instead

    if faith_result.verdict == "OUT OF CONTEXT":
        return "I don't have reliable information on that in my current knowledge base."

    return faith_result.final_answer