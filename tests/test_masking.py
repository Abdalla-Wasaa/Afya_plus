import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afyaplus_agent.privacy.masking import demask_text, mask_text


def test_masks_kenyan_phone_variants():
    variants = [
        "0712345678",
        "0712 345 678",
        "0712-345-678",
        "+254712345678",
        "+254 712 345 678",
        "254712345678",
        "0112345678",
    ]
    for phone in variants:
        result = mask_text(f"Call me on {phone} tomorrow.")
        assert phone not in result.masked_text, f"leaked: {phone}"
        assert "<<PII_PHONE_0>>" in result.masked_text


def test_masks_email():
    result = mask_text("Reach me at jane.doe@afyaplus.co.ke please.")
    assert "jane.doe@afyaplus.co.ke" not in result.masked_text
    assert "<<PII_EMAIL_0>>" in result.masked_text


def test_masks_email_before_phone_to_avoid_corruption():
    result = mask_text("Contact 0712345678@example.com now.")
    assert "0712345678@example.com" not in result.masked_text
    assert result.pii_map["<<PII_EMAIL_0>>"] == "0712345678@example.com"


def test_repeated_value_reuses_same_token():
    result = mask_text("Call 0712345678 or just call 0712345678 again.")
    assert result.masked_text.count("<<PII_PHONE_0>>") == 2
    assert "<<PII_PHONE_1>>" not in result.masked_text


def test_demask_reinserts_original_values():
    original = "My number is 0712345678 and email is jane@example.com."
    result = mask_text(original)
    restored = demask_text(result.masked_text, result.pii_map)
    assert restored == original


def test_demask_ignores_unknown_tokens():
    text = "Here is a token <<PII_PHONE_0>> with no mapping."
    assert demask_text(text, {}) == text


def test_shared_pii_map_resolves_token_recalled_in_a_later_turn():
    # Simulates ConversationSession.pii_map being threaded across two turns:
    # a token minted in turn 1 must still de-mask correctly in turn 2, even
    # though turn 2's raw input contains no PII of its own.
    session_pii_map: dict[str, str] = {}

    turn1 = mask_text("My number is 0712345678.", session_pii_map)
    assert turn1.masked_text == "My number is <<PII_PHONE_0>>."

    turn2_model_output = "You told me your number was <<PII_PHONE_0>>."
    restored = demask_text(turn2_model_output, session_pii_map)
    assert restored == "You told me your number was 0712345678."


def test_mask_text_rejects_non_string():
    try:
        mask_text(12345)
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-string input")
