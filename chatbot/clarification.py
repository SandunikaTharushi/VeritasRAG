"""Clarifying questions: judging the user's reply, finding and saving the pending note."""
from .clients import client
from .config import CLARIFY_KEY, CLARIFY_MODEL
from .messages import history_snippet, parse_json


def evaluate_clarification_reply(pending, reply, history_messages) -> dict:
    """
    Judge the user's reply to a clarifying question.
    Returns {"outcome": RESOLVED | STILL_UNCLEAR | NEW_QUESTION,
             "resolved_question": str | None,
             "chosen": [section titles]}
    """
    titles = [o["label"] for o in pending.get("options", [])]
    options_text = "\n".join(f"- {t}" for t in titles) or "(none recorded)"

    prompt = f"""You are checking a user's reply to a clarifying question asked by a company IT-helpdesk chatbot.

Conversation so far:
{history_snippet(history_messages)}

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
- If the user names a specific subject that is NOT in the list of options (for example "I mean my printer"), that is RESOLVED with "chosen" set to an empty list. It is NOT STILL_UNCLEAR, even if you think the chatbot may not cover that subject. In that case resolved_question must be the original question applied to what the user named (for example "How long does it take for my printer?").
- If only ONE option was offered, the chatbot was asking the user to confirm it. A reply like "yes", "yeah", "correct" or "that one" means RESOLVED with that option in "chosen". A reply like "no" or "not that" means STILL_UNCLEAR.
- "chosen" may only contain option names copied exactly from the list. If the user named something that is not in the list, use an empty list.
- Otherwise set resolved_question to null.
"""
    response = client.chat.completions.create(
        model=CLARIFY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    data = parse_json(response.choices[0].message.content or "{}")

    offered = {t.lower(): t for t in titles}
    chosen = []
    for c in data.get("chosen", []) or []:
        t = offered.get(str(c).strip().lower())
        if t and t not in chosen:
            chosen.append(t)
    data["chosen"] = chosen
    return data


def find_pending_clarification(messages, user_idx):
    """
    If the assistant's last message was a clarifying question, return its saved
    state. Expected shape of the history:
        [..., user (has "clarification" state), assistant (the question), current user]
    """
    if user_idx >= 2:
        prev_assistant = messages[user_idx - 1]
        prev_user = messages[user_idx - 2]
        if prev_assistant.get("role") == "assistant" and prev_user.get("role") == "user":
            state = prev_user.get(CLARIFY_KEY)
            if state and state.get("clarifying_question") == prev_assistant.get("content"):
                return state
    return None


def ask_clarification(messages, user_idx, original_question, options, attempts) -> str:
    """
    Build the clarifying question from the KB SECTION TITLES only, remember that
    a reply is pending (stored on the user's message), and return the text.
    """
    labels = [o["label"] for o in options]
    if len(labels) == 1:
        joined = labels[0]
    elif len(labels) == 2:
        joined = f"{labels[0]} or {labels[1]}"
    else:
        joined = ", ".join(labels[:-1]) + f", or {labels[-1]}"

    if attempts <= 1:
        text = f"To make sure I give you the right answer, are you asking about {joined}?"
    else:
        text = f"I want to be sure I help with the right thing. Are you asking about {joined}?"

    messages[user_idx][CLARIFY_KEY] = {
        "original_question": original_question,
        "clarifying_question": text,
        "options": options,
        "attempts": attempts,
    }
    return text
