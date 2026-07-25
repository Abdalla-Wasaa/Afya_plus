"""End-to-end request pipeline: mask -> orchestrate -> de-mask.

This module is the seam between "run as a script" (today) and "run behind
an API" (future): `handle_message` takes plain strings in and out and knows
nothing about stdin/stdout, so a future FastAPI/Flask route can call it
directly with no changes to the agent, tools, or RAG layers.
"""

from __future__ import annotations

import logging

from afyaplus_agent.memory.session import ConversationSession
from afyaplus_agent.privacy.masking import demask_text, mask_text

logger = logging.getLogger(__name__)


def handle_message(agent, session: ConversationSession, user_input: str) -> str:
    """Run one turn of the AfyaPlus agent for a given conversation session.

    Args:
        agent: A compiled agent graph from `afyaplus_agent.agent.build_agent`.
        session: The conversation thread this message belongs to.
        user_input: Raw text as typed by the user (may contain real PII).

    Returns:
        The agent's final response with any masked PII re-inserted.
    """
    mask_result = mask_text(user_input, session.pii_map)

    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": mask_result.masked_text}]},
            config=session.runnable_config,
        )
    except Exception as exc:  # noqa: BLE001 - keep the CLI loop alive on model/tool errors
        logger.exception("Agent invocation failed")
        return f"Sorry, something went wrong processing that request: {exc}"

    raw_output = _extract_text(response)
    # Use session.pii_map (not mask_result.pii_map, though they're the same
    # object) to make explicit that de-masking must resolve tokens the model
    # may have recalled from any earlier turn in this thread, not just this one.
    return demask_text(raw_output, session.pii_map)


def _extract_text(response: object) -> str:
    """Pull the final assistant message out of a LangGraph agent response."""
    if isinstance(response, dict) and "messages" in response and response["messages"]:
        return str(response["messages"][-1].content)
    return str(response)
