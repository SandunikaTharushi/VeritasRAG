import os
import re
from dotenv import load_dotenv
from openai import OpenAI

from input_filtering.veritasrag_input_filter import InputGuardrail, GuardrailSettings
from faithfulness_guardrail.rag_faithfulness_checker import check_faithfulness
from question_quality import check_ambiguity, check_usefulness, is_useful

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

    question = messages[user_idx]["content"]
    is_chitchat = _is_chitchat(question)
    conversation = "\n".join(
        f'{message.get("role", "unknown")}: {message.get("content", "")}'
        for message in messages
    )

    # Ask for missing details before the knowledge-base answer flow starts.
    if not is_chitchat:
        ambiguity_result = check_ambiguity(client, question, conversation)
        if (
            ambiguity_result.is_ambiguous
            and ambiguity_result.confidence >= 0.70
            and ambiguity_result.clarifying_question
        ):
            return ambiguity_result.clarifying_question

    source_text = _load_knowledge_base()

    # 2. Inject KB content ONLY for real questions — chit-chat gets no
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

    # 3. Get the model's response
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=messages_for_model,
    )
    raw_answer = response.choices[0].message.content

    # 4. Chit-chat does not need KB faithfulness or usefulness validation.
    if is_chitchat:
        return raw_answer

    final_answer = raw_answer

    # 5. Verify grounding when a knowledge base is available.
    if source_text.strip():
        try:
            faith_result = check_faithfulness(
                answer=raw_answer,
                source_text=source_text,
                api_key=os.getenv("GROQ_API_KEY"),
                question=question,
            )
        except Exception as e:
            print(f"Faithfulness check error: {e}")
        else:
            if faith_result.verdict == "OUT OF CONTEXT":
                return "I don't have reliable information on that in my current knowledge base."
            final_answer = faith_result.final_answer

    # 6. Check whether the final answer actually addresses the question.
    usefulness_result = check_usefulness(client, question, final_answer)
    if not is_useful(usefulness_result):
        return (
            "I could not generate a sufficiently relevant answer. "
            "Please provide a little more detail about your question."
        )

    return final_answer