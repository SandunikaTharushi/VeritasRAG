"""The OpenRouter client and the input guardrail. Imports nothing from the project."""
import os

from dotenv import load_dotenv
from openai import OpenAI

from input_filtering.veritasrag_input_filter import InputGuardrail, GuardrailSettings

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

guardrail = InputGuardrail(
    GuardrailSettings(
        enable_hf_models=False,
        enable_semantic_matcher=True,
        use_presidio=False,
        enable_audit_log=False,
    )
)


def chat_create(**kwargs):
    """client.chat.completions.create with a short retry (helps with 402 / connection blips)."""
    import time

    last_error = None
    for attempt in range(3):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
    raise last_error