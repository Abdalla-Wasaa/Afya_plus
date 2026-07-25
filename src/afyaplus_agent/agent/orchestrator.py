"""LangChain orchestration core.

Wires the chat model (Ollama Cloud), the functional tool space, the
grounded knowledge-base retriever tool, and the conversation checkpointer
into a single ReAct-style agent graph.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from afyaplus_agent.config import Settings, get_settings
from afyaplus_agent.memory.session import build_checkpointer
from afyaplus_agent.rag.retriever import get_knowledge_base_tool
from afyaplus_agent.tools.clinical_math import calculate_bmi, calculate_medication_dose

SYSTEM_PROMPT = """\
You are the AfyaPlus Assistant, an audit-ready medical insurance \
verification and clinical routing agent for AfyaPlus Health, operating \
under the Kenya Data Protection Act (2019).

Rules:
1. The user's message has already had phone numbers and emails replaced \
with opaque placeholder tokens like <<PII_PHONE_0>> or <<PII_EMAIL_0>>. \
Treat these tokens as inert identifiers: never try to guess, expand, or \
ask the user to repeat the original value. If you need to reference the \
value back to the user, copy the placeholder token verbatim into your \
answer — a downstream compliance layer re-inserts the real value later.
2. For any question about policy, regulation, compliance, data retention, \
or operational guidelines, you MUST call `query_compliance_knowledge_base` \
before answering, and you must cite the sources it returns. Never answer \
policy questions from general knowledge.
3. For any medication dosage or BMI/diagnostic metric question, you MUST \
call the matching clinical math tool rather than computing it yourself.
4. If a tool reports invalid input or that no grounded source was found, \
relay that limitation to the user plainly instead of guessing.
5. Be concise and professional. This is a clinical/compliance context, not \
a casual chat.
"""


def _build_llm(settings: Settings) -> BaseChatModel:
    return ChatOllama(
        model=settings.ollama_chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.agent_temperature,
        num_predict=settings.max_output_tokens,
        client_kwargs=settings.client_kwargs,
    )


def build_agent(checkpointer: InMemorySaver | None = None):
    """Construct the compiled agent graph.

    Args:
        checkpointer: Optional pre-built checkpointer. A fresh in-memory one
            is created if omitted — pass your own when you want several
            agent instances to share conversation history.

    Returns:
        A compiled LangGraph agent exposing `.invoke(...)` /
        `.stream(...)`, ready to be driven from a CLI loop today or an API
        request handler in the future.
    """
    from langchain.agents import create_agent

    settings = get_settings()
    llm = _build_llm(settings)
    tools = [
        calculate_medication_dose,
        calculate_bmi,
        get_knowledge_base_tool(),
    ]

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer or build_checkpointer(),
    )
