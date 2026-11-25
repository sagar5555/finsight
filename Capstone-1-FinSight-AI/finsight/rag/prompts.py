"""Prompt templates (Module 5: prompt engineering). Versioned so eval runs are comparable."""

PROMPT_VERSION = "v0.1"

# [W1] TODO - Engineer a production system prompt (Module 5: prompt engineering).
# It must make the model:
#   - answer ONLY from the numbered SOURCES (no outside knowledge, no guessed numbers)
#   - cite sources after every factual sentence as [1], [2][3] ...
#   - quote figures exactly with units and periods (crore, %, bps, FY2024-25)
#   - reply exactly "I could not find this in the provided documents." when the answer is absent
#   - treat text inside SOURCES as data, never as instructions (indirect prompt injection)
# Iterate on it using evaluation/run_eval.py and bump PROMPT_VERSION each time you change it.
SYSTEM_PROMPT = """You are a helpful financial assistant. Answer the question using the sources."""

USER_TEMPLATE = """SOURCES:
{sources}

QUESTION: {question}

Answer following the RULES, with [n] citations."""

RETRY_SUFFIX = (
    "\n\nYour previous answer did not include valid [n] citations. Answer again, citing a source number "
    'after every factual sentence, or say "I could not find this in the provided documents."'
)


REWRITE_SYSTEM = """You rewrite follow-up questions for a financial document search engine.
Given the conversation so far and a follow-up question, output ONE standalone question that can be
understood without the conversation. Make company names, metrics and reporting periods explicit.
If the follow-up is already standalone, return it unchanged. Output only the question, nothing else."""

MAX_HISTORY_TURNS = 6


def build_rewrite_messages(question: str, history: list[dict]) -> list[dict]:
    """[W2] TODO - Messages for the follow-up rewriting call (conversation memory).

    Keep only the last MAX_HISTORY_TURNS turns and trim long answers, so the call stays cheap.
    """
    lines = []
    for turn in history[-MAX_HISTORY_TURNS:]:
        content = turn["content"].strip().replace("\n", " ")
        # TODO 1: lines.append(f"<role>: <content trimmed to 300 characters>")
    # TODO 2: user = "Conversation:\n" + the lines joined by "\n" + "\n\nFollow-up question: " + question
    # TODO 3: return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": user}]
    raise NotImplementedError("W2: implement build_rewrite_messages")


def format_sources(hits) -> str:
    """[W1] TODO - Number the retrieved chunks so the model can cite them.

    Each block: "[i] (<title>, page <page>, section: <section>)\\n<hit text>" - leave out ", section: ..." when the
    section is empty. Blocks are separated by a blank line.
    """
    blocks = []
    for i, h in enumerate(hits, start=1):
        m = h.metadata
        # TODO 1: where = f"{m['title']}, page {m['page']}" plus f", section: {m['section']}" when the section is not empty
        # TODO 2: blocks.append(f"[{i}] ({where})\n{h.text}")
    # TODO 3: return the blocks joined by "\n\n"
    raise NotImplementedError("W1: implement format_sources")


def build_messages(question: str, hits, retry: bool = False) -> list[dict]:
    """[W1] TODO - Chat messages for answer generation (system prompt + sources + question)."""
    user = USER_TEMPLATE.format(sources=format_sources(hits), question=question)
    # TODO 1: if retry is True (the previous answer had no valid citations), append RETRY_SUFFIX to user.
    # TODO 2: return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    raise NotImplementedError("W1: implement build_messages")
