"""Stateful conversation memory for multi-turn interactions.

The agent is backed by a LangGraph checkpointer, keyed by `thread_id`, so
message history is reloaded automatically on every turn instead of being
threaded through manually. A `ConversationSession` is just the handle a
caller (today: the CLI loop; tomorrow: an API request handler) uses to keep
talking to the same thread.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from langgraph.checkpoint.memory import InMemorySaver


@dataclass
class ConversationSession:
    """A single stateful conversation thread.

    `pii_map` accumulates token -> original-value mappings across every
    turn in this thread (not just the current one). This matters because
    the model can recall and echo a PII placeholder token from an earlier
    turn's conversation history — de-masking must be able to resolve that
    token even though it wasn't masked in the current turn's input.
    """

    thread_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    pii_map: dict[str, str] = field(default_factory=dict)

    @property
    def runnable_config(self) -> dict:
        """Config to pass as `agent.invoke(..., config=...)` for this thread."""
        return {"configurable": {"thread_id": self.thread_id}}


def build_checkpointer() -> InMemorySaver:
    """Create a fresh in-process conversation checkpointer.

    `InMemorySaver` is sufficient for a single script run. Swap it for a
    persistent LangGraph checkpointer (e.g. `SqliteSaver`, `PostgresSaver`)
    when this system graduates into a long-running API so history survives
    process restarts across requests.
    """
    return InMemorySaver()
