import numpy as np
from dataclasses import dataclass
from typing import Optional, Any

@dataclass
class Decision:
    """
    Represents a decision made by the rule engine.
    """
    action: str       # 'notify', 'digest', 'mute'
    message_type: str  # 'personal', 'urgent', 'event', 'payment', 'business_update', 'promotion', 'greeting', 'forward', 'spam', 'scam', 'unknown'
    reason: str        # human-readable explanation
    confidence: float  # base confidence before calibration
    rule_name: str     # for logging/debugging which rule fired


def evaluate_rules(ctx: Any) -> Optional[Decision]:
    """
    Evaluates rules in strict priority order to make a deterministic decision.
    Returns a Decision if a rule matches, otherwise returns None to trigger LLM.
    
    Args:
        ctx: MessageContext dataclass instance with boolean flags and scores.
        
    Returns:
        Optional[Decision]: The decision made by the rule engine, or None.
    """
    # Priority 1 (5a): Scam & Safety Protection
    if not getattr(ctx, 'business_verified', False) and getattr(ctx, 'business_domain_mismatch', False) and getattr(ctx, 'business_reports_30d', 0) > 15:
        return Decision(action='mute', message_type='scam', reason='Unverified business, domain mismatch, and high report count', confidence=0.92, rule_name='Priority 1: Unverified + Domain Mismatch + High Reports')
        
    if getattr(ctx, 'contains_prompt_injection', False):
        return Decision(action='mute', message_type='scam', reason='Prompt injection detected', confidence=0.90, rule_name='Priority 1: Prompt Injection')
        
    if getattr(ctx, 'contains_credential_phishing', False) and getattr(ctx, 'sender_trust_score', 0.5) < 0.40 and not getattr(ctx, 'business_verified', False):
        return Decision(action='mute', message_type='scam', reason='Credential phishing, low trust, unverified', confidence=0.88, rule_name='Priority 1: Credential Phishing')

    # Priority 2 (5b): User Opt-Out & Marketing
    if getattr(ctx, 'user_opted_out', False) and getattr(ctx, 'is_promotional', False):
        return Decision(action='mute', message_type='promotion', reason='User opted out of promotional content', confidence=0.85, rule_name='Priority 2: User Opt-Out + Promotion')

    # Priority 3 (5c): Chain-Forward & Greeting Spam
    if getattr(ctx, 'forwarded_count', 0) >= 5 and getattr(ctx, 'sender_trust_score', 0.5) < 0.45:
        msg_type = 'forward' if getattr(ctx, 'has_chain_forward_markers', False) else 'greeting'
        return Decision(action='mute', message_type=msg_type, reason='High forwarded count and low sender trust', confidence=0.84, rule_name='Priority 3: Chain-Forward / Greeting Spam')

    # Priority 4 (5d): Urgent Operational Notices
    group_type = getattr(ctx, 'group_type', '')
    if getattr(ctx, 'is_direct_mention', False) and getattr(ctx, 'sender_is_group_admin', False) and group_type in ['society', 'coworker', 'school_group']:
        msg_type = 'urgent' if getattr(ctx, 'has_time_pressure', False) else 'personal'
        return Decision(action='notify', message_type=msg_type, reason='Direct mention by group admin in important group', confidence=0.88, rule_name='Priority 4: Admin Direct Mention')

    if getattr(ctx, 'sender_is_group_admin', False) and group_type in ['society', 'school_group'] and getattr(ctx, 'has_time_pressure', False):
        return Decision(action='notify', message_type='urgent', reason='Group admin message with time pressure in important group', confidence=0.89, rule_name='Priority 4: Admin Time Pressure')

    # Priority 4b: Payment and operational updates
    if getattr(ctx, 'conversation_type', '') == 'business' and getattr(ctx, 'business_verified', False):
        if getattr(ctx, 'has_payment_signal', False) or getattr(ctx, 'has_refund_signal', False):
            return Decision(action='notify', message_type='payment', reason='Verified business message with payment or refund signal', confidence=0.87, rule_name='Priority 4b: Business Payment')

        if getattr(ctx, 'has_delivery_signal', False) or getattr(ctx, 'has_business_update_signal', False):
            return Decision(action='digest', message_type='business_update', reason='Verified business update without urgent payment signal', confidence=0.81, rule_name='Priority 4b: Business Update')

    if getattr(ctx, 'conversation_type', '') == 'business' and getattr(ctx, 'has_business_update_signal', False):
        if getattr(ctx, 'has_payment_signal', False) or getattr(ctx, 'has_refund_signal', False):
            return Decision(action='notify', message_type='payment', reason='Business update includes payment or refund signal', confidence=0.83, rule_name='Priority 4b: Business Update Payment')

        if getattr(ctx, 'sender_trust_score', 0.5) >= 0.45 or getattr(ctx, 'has_strong_historical_evidence', False):
            return Decision(action='digest', message_type='business_update', reason='Business message with update/review signal', confidence=0.79, rule_name='Priority 4b: Business Update General')

    if getattr(ctx, 'conversation_type', '') == 'group' and (getattr(ctx, 'has_payment_signal', False) or getattr(ctx, 'has_refund_signal', False)):
        msg_type = 'payment'
        action = 'notify' if getattr(ctx, 'has_time_pressure', False) or getattr(ctx, 'sender_is_group_admin', False) else 'digest'
        return Decision(action=action, message_type=msg_type, reason='Group message with payment or refund signal', confidence=0.84 if action == 'notify' else 0.76, rule_name='Priority 4b: Group Payment')

    # Priority 5 (5e): Non-Urgent Safe Digest Rules - TRUST-GATED
    sender_trust = getattr(ctx, 'sender_trust_score', 0.5)
    is_trusted = sender_trust >= 0.50 or getattr(ctx, 'business_verified', False) or getattr(ctx, 'user_is_group_member', False)
    
    if is_trusted and getattr(ctx, 'has_casual_indicator', False):
        msg_type = 'greeting' if getattr(ctx, 'is_greeting_text', False) else 'personal'
        return Decision(action='digest', message_type=msg_type, reason='Trusted sender with casual indicator', confidence=0.80, rule_name='Priority 5: Trusted Casual/Greeting')

    # Fallback: Triggers LLM
    return None
