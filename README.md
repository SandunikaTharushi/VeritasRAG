# VeritasRAG

**Veritas** (Latin: *truth*) + **RAG** (Retrieval-Augmented Generation) — a RAG chatbot pipeline built around verifying that its answers are actually true to a real knowledge base, not just generated.

## What This Project Does

VeritasRAG wraps a general-purpose AI chatbot in three layers of protection:

1. **Input Filtering** (`input_filtering/`) — screens every user message for unsafe or malicious content before it ever reaches the language model.
2. **Knowledge-Base Grounding** — feeds the model real, relevant content before it answers, instead of relying on general training data alone.
3. **Faithfulness Checking** (`faithfulness_guardrail/`) — independently verifies every generated answer against the knowledge base before it's shown to the user, catching hallucinated or unsupported claims.

A disposable Streamlit chatbot (`chatbot/`) demonstrates the full pipeline working end to end. The two guardrail modules have no dependency on the chatbot itself, and can be integrated into any other application — see `docs/VeritasRAG_Deployment_Guide.pdf`, Section 8.

## Project Structure

VeritasRAG/
├── input_filtering/ # Standalone input safety guardrail
├── faithfulness_guardrail/ # Standalone output faithfulness checker
├── chatbot/ # Streamlit test chatbot (disposable test harness)
├── knowledge_base/ # Sample knowledge base content
├── docs/ # Theory guide, test cases, deployment guide, architecture diagrams
├── requirements.txt
├── .env.example
└── download_models.py # Optional — pre-downloads optional local ML models


## Getting Started

Full step-by-step setup instructions, including prerequisites, API key setup, and troubleshooting, are in **`docs/VeritasRAG_Deployment_Guide.pdf`**.

Quick version:
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env            # then fill in your API keys
streamlit run chatbot/chat_app.py
```

## Documentation

| Document | Purpose |
|---|---|
| `docs/VeritasRAG_Theory_Guide_Plain_Language.pdf` | Complete explanation of how the system works, written for any audience |
| `docs/VeritasRAG_Test_Cases.pdf` | 30-case test suite covering the full system |
| `docs/VeritasRAG_Deployment_Guide.pdf` | Step-by-step setup and troubleshooting tutorial |

## Known Limitations

See `docs/VeritasRAG_Theory_Guide_Plain_Language.pdf`, Section 11, for the full list. Notably: the faithfulness checker can under-verify answers requiring inference across multiple facts, and knowledge-base content is currently injected in full rather than chunked for retrieval.

## Team

_Add current team member names here._

## Workflow

**Branches** — one per task, branched from `main`, deleted after merging:

| Prefix | Used for | Example |
|---|---|---|
| `feature/` | New functionality | `feature/content-relevance-checking` |
| `fix/` | Bug fixes | `fix/knowledge-base-path` |
| `docs/` | Documentation only | `docs/update-readme` |
| `refactor/` | Restructuring, no behavior change | `refactor/folder-reorganization` |
| `chore/` | Maintenance (deps, config, cleanup) | `chore/remove-torchvision` |

**Commits** — [Conventional Commits](https://www.conventionalcommits.org) format:
Example: `fix(chatbot): skip KB context and faithfulness check for chit-chat messages`

**Pull requests** — open a PR into `main`, get at least one team member to review, then merge and delete the branch.

## Notes

- This repository was started fresh; it does not carry over commit history from the team's earlier working repository.
- API keys are never committed — see `.env.example` for the required environment variables.