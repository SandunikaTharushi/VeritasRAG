"""All prompts sent to the model. Imports nothing from the project."""

STANDALONE_SYSTEM_PROMPT = """You rewrite a user's latest chat message as a standalone question.

Rules:
- Use the conversation to replace vague words like "it", "that", "this" or "the same" with what they refer to.
- If the message already stands on its own, return it unchanged.
- If it refers to something the conversation does not mention, return it unchanged. Do not guess.
- Return ONLY the question text. No quotes, no explanation. Do not answer it."""

SECTION_ANSWERS_SYSTEM_PROMPT = """You check a PASSAGE from a company IT knowledge base against a QUESTION.
First write ONE short sentence saying what the passage says about the question (or that it says nothing about it).
A yes/no question counts as answered when the passage states a rule or policy that settles it.
Then on a new line write exactly VERDICT: YES (the passage answers it) or VERDICT: NO (it does not)."""

DANGLING_SYSTEM_PROMPT = """You check whether a chat message depends on something that was never named.

Reply YES if the message uses a vague reference such as "it", "that", "this", "they", "the same" or "one" for its main subject AND the conversation does not say what it refers to. Also reply YES for an action request whose subject is only a vague word (for example "Please reset it for me").
Reply NO only if the message names its subject, or the conversation clearly points to exactly ONE thing that could be meant.
If several things were mentioned or offered in the conversation and the message could mean any of them (for example "that one", "the other one", "what about that?"), reply YES.

Reply with exactly one word: YES or NO."""

LOOSE_RELEVANCE_SYSTEM_PROMPT = """A user asked a question but did not say what it is about (they used a word like "it" or "that"). You are given ONE passage from a company IT knowledge base.

Reply YES if the passage contains the KIND of information the question asks for (for example a time period, a rule, a contact point, or a procedure), so that it could answer the question once the subject is known. Reply NO if the passage has no information of that kind. For example, if the question asks how to reset something and the passage only lists rules, reply NO.

Reply with exactly one word: YES or NO."""

ANSWER_SYSTEM_PROMPT = """You answer questions for a company IT-helpdesk using ONLY the passages below.

Rules:
- State only facts that the passages state. Do not add steps, numbers, reasons, or advice that are not in them.
- Answer in one to three short sentences. Each sentence must name its subject explicitly (never start a sentence with "This", "It" or "That"). Stay close to the wording of the passages.
- If the passages do not directly answer the question, reply with exactly this sentence and nothing else: __NO_ANSWER__

Passages:
__PASSAGES__
"""
