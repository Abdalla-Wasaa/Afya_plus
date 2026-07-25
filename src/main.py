"""AfyaPlus enterprise RAG agent — runnable entry point.

    python src/main.py

Reads input interactively from the terminal, runs it through the full
pipeline (privacy masking -> LangChain agent with tools + grounded RAG ->
compliance de-masking), and prints the result. All conversation turns in
one run share a single stateful session (thread), so multi-turn context is
preserved until the process exits.
"""

from __future__ import annotations

import logging
import sys

from afyaplus_agent.agent.orchestrator import build_agent
from afyaplus_agent.memory.session import ConversationSession
from afyaplus_agent.pipeline import handle_message

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    print("AfyaPlus Enterprise RAG Agent — type 'exit' or 'quit' to stop.\n")

    try:
        agent = build_agent()
    except RuntimeError as exc:
        print(f"Startup failed: {exc}", file=sys.stderr)
        sys.exit(1)

    session = ConversationSession()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        answer = handle_message(agent, session, user_input)
        print(f"AfyaPlus Assistant: {answer}\n")


if __name__ == "__main__":
    main()
