"""Settings you may change. The core logic in chat_logic.py reads these values.

Safe to edit: model names, limits, on/off switches, guardrail options, retry values.
API keys do NOT go here. They stay in the .env file.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Debugging: add VERITAS_DEBUG=1 to .env to print each step in the terminal ---
DEBUG = os.getenv("VERITAS_DEBUG", "0") == "1"

# --- Knowledge base: the text file the chatbot answers from ---
KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.txt")

# --- Models ---
ANSWER_MODEL = "openai/gpt-4o-mini"
CLARIFY_MODEL = "openai/gpt-4o-mini"
# Embedding model for ranking sections (same one the faithfulness checker uses).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Limits ---
CANDIDATE_SECTIONS = 6          # how many top sections get checked. Small KBs
# (6 sections or fewer) are checked IN FULL, so a
# valid option can never be missed by the ranking.
MAX_FALLBACK_SECTIONS = 6       # if embeddings fail, check at most this many
MAX_CLARIFY_ATTEMPTS = 2        # clarifying questions asked before giving up

# --- Switches ---
# If True: when no section supports the question, the answer sent to the
#   checker is the fixed "not in the provided context" sentence (no answer
#   model call, so it cannot guess).
# If False: the answer model is still asked, using the top matching sections.
ABSTAIN_WITHOUT_EVIDENCE = True

# If False: the checker verifies the answer against the section(s) the answer
#   was written from (more precise scores).
# If True:  the checker verifies against the whole knowledge base.
VERIFY_AGAINST_FULL_KB = False

# --- Input guardrail options (see input_filtering/veritasrag_input_filter.py) ---
GUARDRAIL_ENABLE_HF_MODELS = False
GUARDRAIL_ENABLE_SEMANTIC_MATCHER = True
GUARDRAIL_USE_PRESIDIO = False
GUARDRAIL_ENABLE_AUDIT_LOG = False

# --- Retry for failed model calls (for example OpenRouter 402 / connection errors) ---
RETRY_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 3         # waits 3 s, then 6 s, between attempts
