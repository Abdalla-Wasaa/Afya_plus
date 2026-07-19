"""Privacy-masking middleware.

Raw user input is scanned for Kenyan PII (phone numbers, emails) before it
ever reaches the LLM or is written to conversation memory. Matches are
swapped for opaque placeholder tokens; the mapping is held only in-process
and used to re-inject the original values into the final approved response
(see `afyaplus_agent.privacy.demasking` usage in the agent runner).

This satisfies the Kenya Data Protection Act (2019) principle that personal
data must not be processed beyond what is necessary — the model itself never
observes a real phone number or email address.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Kenyan mobile numbers: leading `0`, `254`, or `+254` trunk/country code,
# followed by a `7` or `1` prefix (Safaricom/Airtel/Telkom ranges) and 8 more
# digits. Every digit after the prefix may have an optional space or hyphen
# separator before it, so "0712 345 678", "0712-345-678", "+254 712345678"
# and "254712345678" all match despite different grouping conventions.
PHONE_PATTERN = re.compile(r"(?:\+254|254|0)[\s-]?[17]\d(?:[\s-]?\d){7}\b")

# Standard email address pattern.
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@dataclass
class MaskResult:
    """Outcome of masking one piece of text."""

    masked_text: str
    pii_map: dict[str, str] = field(default_factory=dict)


def _replace_matches(text: str, pattern: re.Pattern[str], label: str, pii_map: dict[str, str]) -> str:
    """Replace every regex match with a unique placeholder token.

    Existing entries already in `pii_map` are reused if the exact same raw
    value repeats, so a phone number mentioned twice in one message maps to
    the same token both times.
    """
    value_to_token = {v: k for k, v in pii_map.items() if k.startswith(f"<<PII_{label}_")}

    def _replace(match: re.Match[str]) -> str:
        raw_value = match.group(0)
        if raw_value in value_to_token:
            return value_to_token[raw_value]
        token = f"<<PII_{label}_{len(value_to_token)}>>"
        value_to_token[raw_value] = token
        pii_map[token] = raw_value
        return token

    return pattern.sub(_replace, text)


def mask_text(text: str, pii_map: dict[str, str] | None = None) -> MaskResult:
    """Detect and mask Kenyan phone numbers and email addresses.

    Emails are masked before phone numbers because a local-part like
    ``0712345678@example.com`` would otherwise be partially consumed by the
    phone pattern first, corrupting the email match.

    Args:
        text: Raw, unmasked user input.
        pii_map: An existing token map to extend, e.g.
            `ConversationSession.pii_map`. Pass the same map across every
            turn in a conversation so that (a) a value repeated in a later
            turn reuses its original token, and (b) a token the model
            recalls from earlier conversation history can still be
            de-masked correctly at the end of the current turn. Omit for a
            one-off, turn-scoped masking with no cross-turn recall.

    Returns:
        A `MaskResult` with the sanitized text and the (possibly extended)
        token -> original value map needed later to de-mask the model's
        response.
    """
    if not isinstance(text, str):
        raise TypeError(f"mask_text expects a string, got {type(text).__name__}")

    pii_map = {} if pii_map is None else pii_map
    masked = _replace_matches(text, EMAIL_PATTERN, "EMAIL", pii_map)
    masked = _replace_matches(masked, PHONE_PATTERN, "PHONE", pii_map)
    return MaskResult(masked_text=masked, pii_map=pii_map)


def demask_text(text: str, pii_map: dict[str, str]) -> str:
    """Re-inject original PII values into an approved model response.

    Args:
        text: Model output that may still contain placeholder tokens.
        pii_map: The mapping produced by `mask_text` for this conversation turn.

    Returns:
        The text with every known placeholder token replaced by its original
        value. Unknown tokens (not present in `pii_map`) are left untouched.
    """
    if not pii_map:
        return text
    for token, original_value in pii_map.items():
        text = text.replace(token, original_value)
    return text
