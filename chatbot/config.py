"""Settings and constants. Imports nothing from the project."""
import os

from dotenv import load_dotenv

load_dotenv()

# Optional debug output. Turn on by adding VERITAS_DEBUG=1 to your .env file.
# Prints what each step decided (in the terminal only, never to the user).
DEBUG = os.getenv("VERITAS_DEBUG", "0") == "1"


def debug(label, value=""):
    if DEBUG:
        print(f"[VERITAS DEBUG] {label}: {value}")


# Same folder depth as the old chat_logic.py, so the ".." still points at the project root.
KB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "knowledge_base", "sample_kb.txt")
)

ANSWER_MODEL = "openai/gpt-4o-mini"
CLARIFY_MODEL = "openai/gpt-4o-mini"
CLARIFY_KEY = "clarification"
MAX_CLARIFY_ATTEMPTS = 2
CANDIDATE_SECTIONS = 6          # how many top sections get checked. Small KBs
# (6 sections or fewer) are checked IN FULL, so a
# valid option can never be missed by the ranking.
MAX_FALLBACK_SECTIONS = 6       # if embeddings fail, check at most this many

# If True: when no section supports the question, the answer sent to the
#   checker is the fixed "not in the provided context" sentence (no answer
#   model call, so it cannot guess).
# If False: the answer model is still asked, using the top matching sections.
ABSTAIN_WITHOUT_EVIDENCE = True

# If False: the checker verifies the answer against the section(s) the answer
#   was written from (more precise scores).
# If True:  the checker verifies against the whole knowledge base.
VERIFY_AGAINST_FULL_KB = False

# This exact sentence contains a phrase the checker already recognises as
# "not in the context", so it is judged OUT OF CONTEXT.
NO_ANSWER_SENTENCE = "This information is not in the provided context."
