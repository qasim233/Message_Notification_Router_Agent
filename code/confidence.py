import numpy as np
from typing import Any

def calibrate_confidence(base_confidence: float, ctx: Any, has_rule_match: bool, llm_agreed: bool, action: str = '') -> float:
    """
    Calibrates confidence score based on historical evidence, cross-layer agreement, and safety features.
    
    Args:
        base_confidence: The base confidence score (from rule engine or LLM).
        ctx: MessageContext dataclass instance.
        has_rule_match: Whether a deterministic rule matched.
        llm_agreed: Whether the LLM agreed with the rule's decision.
        
    Returns:
        float: Calibrated confidence score bounded between 0.40 and 0.95.
    """
    score = base_confidence
    
    if has_rule_match and llm_agreed:
        score += 0.05  # Cross-layer agreement boost
        
    if getattr(ctx, 'has_strong_historical_evidence', False):
        score += 0.05
        
    business_mismatch = (not getattr(ctx, 'business_verified', False)) and getattr(ctx, 'business_domain_mismatch', False)
    if getattr(ctx, 'contains_prompt_injection', False) or business_mismatch:
        score += 0.06
        
    if getattr(ctx, 'sender_trust_score', 0.50) == 0.50:  # Unknown sender
        score -= 0.04
        
    if getattr(ctx, 'is_in_dnd', False) and action == 'notify':
        score -= 0.03
        
    return float(np.clip(score, 0.40, 0.95))
