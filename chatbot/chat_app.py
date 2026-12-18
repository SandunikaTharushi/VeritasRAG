import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

import streamlit as st
from chatbot import ChatbotPrompts, ChatbotSettings, VeritasChatbot
from chatbot.customize import prompts as custom_prompts
from chatbot.customize import settings as custom_settings
from input_filtering import GuardrailSettings


@st.cache_resource
def get_chatbot() -> VeritasChatbot:
    settings = ChatbotSettings(
        kb_path=custom_settings.KB_PATH,
        answer_model=custom_settings.ANSWER_MODEL,
        clarify_model=custom_settings.CLARIFY_MODEL,
        embedding_model=custom_settings.EMBEDDING_MODEL,
        candidate_sections=custom_settings.CANDIDATE_SECTIONS,
        max_fallback_sections=custom_settings.MAX_FALLBACK_SECTIONS,
        max_clarify_attempts=custom_settings.MAX_CLARIFY_ATTEMPTS,
        abstain_without_evidence=custom_settings.ABSTAIN_WITHOUT_EVIDENCE,
        verify_against_full_kb=custom_settings.VERIFY_AGAINST_FULL_KB,
        retry_attempts=custom_settings.RETRY_ATTEMPTS,
        retry_delay_seconds=custom_settings.RETRY_DELAY_SECONDS,
        debug=custom_settings.DEBUG,
        domain_description="company IT-helpdesk chatbot",
        guardrail_settings=GuardrailSettings(
            enable_hf_models=custom_settings.GUARDRAIL_ENABLE_HF_MODELS,
            enable_semantic_matcher=custom_settings.GUARDRAIL_ENABLE_SEMANTIC_MATCHER,
            use_presidio=custom_settings.GUARDRAIL_USE_PRESIDIO,
            enable_audit_log=custom_settings.GUARDRAIL_ENABLE_AUDIT_LOG,
        ),
        prompts=ChatbotPrompts(
            standalone=custom_prompts.STANDALONE_SYSTEM_PROMPT,
            section_answers=custom_prompts.SECTION_ANSWERS_SYSTEM_PROMPT,
            dangling_reference=custom_prompts.DANGLING_SYSTEM_PROMPT,
            loose_relevance=custom_prompts.LOOSE_RELEVANCE_SYSTEM_PROMPT,
            answer=custom_prompts.ANSWER_SYSTEM_PROMPT,
        ),
    )
    return VeritasChatbot(settings)


st.set_page_config(page_title="AI Chatbot")

st.title("Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "clarification_state" not in st.session_state:
    st.session_state.clarification_state = None

# Show previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    bot = get_chatbot()
    result = bot.ask(
        st.session_state.messages,
        clarification_state=st.session_state.clarification_state,
    )
    st.session_state.clarification_state = result.clarification_state

    with st.chat_message("assistant"):
        st.markdown(result.reply)

    st.session_state.messages.append({"role": "assistant", "content": result.reply})
