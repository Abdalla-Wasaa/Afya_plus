"""Privacy-masking middleware (Kenya Data Protection Act, 2019 compliance)."""

from afyaplus_agent.privacy.masking import MaskResult, demask_text, mask_text

__all__ = ["MaskResult", "demask_text", "mask_text"]
