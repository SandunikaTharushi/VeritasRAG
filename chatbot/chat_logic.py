"""The main entry point: get_ai_response(). Everything else lives in the other modules."""
import os

from faithfulness_guardrail.rag_faithfulness_checker import check_faithfulness

from .clarification import (
    ask_clarification,
    evaluate_clarification_reply,
    find_pending_clarification,
)
from .clients import client, guardrail
from .config import (
    ABSTAIN_WITHOUT_EVIDENCE,
    ANSWER_MODEL,
    MAX_CLARIFY_ATTEMPTS,
    NO_ANSWER_SENTENCE,
    VERIFY_AGAINST_FULL_KB,
    debug,
)
from .knowledge_base import get_sections, load_knowledge_base
from .messages import (
    ALL_REPLY,
    YES_REPLY,
    give_up_message,
    is_chitchat,
    not_covered_message,
    plain_messages,
)
from .section_checks import (
    find_related_sections,
    find_supporting_sections,
    generate_answer,
    has_dangling_reference,
    standalone_question,
)


def get_ai_response(messages):
    user_idx = next((i for i in range(len(messages) - 1, -1, -1)
                     if messages[i].get("role") == "user"), None)
    if user_idx is None:
        return "No user message found."

    # 1. Input filtering (already working)
    input_result = guardrail.check(messages[user_idx].get("content", ""))
    if input_result.decision == "BLOCKED":
        return f"Request blocked: {input_result.reason}"
    messages[user_idx]["content"] = input_result.sanitized_input

    source_text = load_knowledge_base()
    question = messages[user_idx]["content"]
    chitchat = is_chitchat(question)

    # Copy of the history for the model: only role/content, so our extra
    # "clarification" key is never sent to the API.
    history_for_model = plain_messages(messages)

    # 2. Chit-chat, or no knowledge base yet: plain chat, no clarification, no checker.
    if not source_text.strip() or chitchat:
        response = client.chat.completions.create(
            model=ANSWER_MODEL,
            messages=history_for_model,
        )
        return response.choices[0].message.content

    sections, vecs = get_sections(source_text)

    # 3. Is the user replying to a clarifying question we asked?
    standalone = question
    context_sections = None     # the section(s) the answer may use
    resolved_reply = False
    pending = find_pending_clarification(messages, user_idx)
    debug("waiting for a clarification reply?", "yes" if pending else "no")

    if pending:
        try:
            evaluation = evaluate_clarification_reply(
                pending, question, messages[: user_idx + 1],
            )
            outcome = str(evaluation.get("outcome", "")).upper()
        except Exception as e:
            print(f"Clarification reply check error: {e}")
            # fail-open: assume the reply answers the clarifying question
            evaluation = {
                "outcome": "RESOLVED",
                "resolved_question": f"{pending['original_question']} ({question})",
                "chosen": [],
            }
            outcome = "RESOLVED"

        resolved = (evaluation.get("resolved_question") or "").strip()
        chosen = evaluation.get("chosen", [])
        # Safety net: the model sometimes leaves "chosen" empty for a plain
        # "yes" / "all of them". Fill it in ourselves so the user still gets
        # the real answer from the section(s) we offered.
        if outcome == "RESOLVED" and not chosen and pending.get("options"):
            offered = [o["label"] for o in pending["options"]]
            reply_text = question.strip()
            if len(offered) == 1 and YES_REPLY.match(reply_text):
                chosen = offered
            elif ALL_REPLY.match(reply_text):
                chosen = offered
            if chosen:
                resolved = resolved or pending["original_question"]
                debug("filled in 'chosen' from the reply", chosen)

        debug("reply outcome", f"{outcome} | resolved: {resolved!r} | chosen: {chosen}")

        if outcome == "RESOLVED" and resolved:
            standalone = resolved
            resolved_reply = True
            if chosen:
                # The user picked section(s) we offered: answer from exactly those.
                context_sections = [s for s in sections if s["title"] in chosen]
                # Build the question ourselves instead of trusting the model's
                # rewrite (it once pasted the section title in as if it were the
                # thing being asked about, e.g. "Can I install Software Installation?").
                standalone = (
                    f"{pending['original_question']} "
                    f"(The user confirmed they mean: {', '.join(chosen)}. "
                    f"User's reply: \"{question}\")"
                )

        elif outcome == "STILL_UNCLEAR":
            if (pending["attempts"] >= MAX_CLARIFY_ATTEMPTS
                    or len(pending.get("options", [])) <= 1):
                # No second try when there was only one option to confirm
                # (asking the same yes/no question again would just loop).
                return give_up_message(sections)
            return ask_clarification(
                messages, user_idx, pending["original_question"],
                pending["options"], pending["attempts"] + 1,
            )
        # NEW_QUESTION (or anything unexpected): treat as a fresh question below.

    # 4. Find the section(s) that really answer the question; ask if there are 2+.
    ranked = []
    if not context_sections:
        if not resolved_reply and user_idx > 0:
            standalone = standalone_question(messages[: user_idx + 1], question)
        debug("standalone question", standalone)

        # A vague word ("it", "that") with nothing to refer to: ask, but ONLY about
        # knowledge-base sections that hold that kind of information.
        if not resolved_reply and has_dangling_reference(messages[: user_idx + 1], question):
            # Use the user's ORIGINAL wording from here on: the rewrite above may
            # have guessed what "that one" meant.
            standalone = question
            related = find_related_sections(sections, vecs, standalone)
            debug("vague reference -> related sections", [s["title"] for s in related])
            if related:
                options = [{"label": s["title"]} for s in related]
                return ask_clarification(messages, user_idx, standalone, options, 1)
            # Nothing in the KB has that kind of information: fall through, the
            # strict check below ends in the honest "not found" message.

        supporting, ranked = find_supporting_sections(sections, vecs, standalone)
        debug("supporting sections", [s["title"] for s in supporting])

        if len(supporting) >= 2 and not resolved_reply:
            # Several KB topics could answer this -> ask, using ONLY their titles.
            options = [{"label": s["title"]} for s in supporting]
            return ask_clarification(messages, user_idx, standalone, options, 1)

        context_sections = supporting

    # 5. Write the answer from ONLY those section(s).
    if context_sections:
        passages_text = "\n\n".join(f"{s['title']}\n{s['text']}" for s in context_sections)
    elif not ABSTAIN_WITHOUT_EVIDENCE:
        # Option: let the answer model try with the closest sections anyway.
        context_sections = ranked[:2]
        passages_text = "\n\n".join(f"{s['title']}\n{s['text']}" for s in context_sections)
    else:
        passages_text = ""

    if passages_text:
        debug("answer written from sections", [s["title"] for s in context_sections])
        raw_answer = generate_answer(standalone, passages_text)
        check_source = source_text if VERIFY_AGAINST_FULL_KB else passages_text
    else:
        debug("no supporting section", "answer = fixed 'not in the provided context' sentence")
        raw_answer = NO_ANSWER_SENTENCE
        check_source = source_text
    debug("answer sent to the faithfulness checker", raw_answer)

    # 6. Faithfulness check — EVERY knowledge-base answer goes through it.
    try:
        faith_result = check_faithfulness(
            answer=raw_answer,
            source_text=check_source,
            api_key=os.getenv("GROQ_API_KEY"),
            question=standalone,
        )
    except Exception as e:
        print(f"Faithfulness check error: {e}")
        if raw_answer == NO_ANSWER_SENTENCE:
            return not_covered_message(sections)
        return raw_answer  # fail-open for now — decide as a team if this should fail-closed instead

    debug("faithfulness verdict", faith_result.verdict)
    debug("grounded claims", getattr(faith_result, "grounded_claims", []))
    debug("removed claims", getattr(faith_result, "hallucinated_claims", []))

    if faith_result.verdict == "OUT OF CONTEXT":
        return not_covered_message(sections)

    return faith_result.final_answer