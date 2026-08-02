"""
Module 6: LLM Reasoning Engine

Routes ambiguous messages (~30-40%) not resolved by deterministic rules.
Uses a 3-tier fallback strategy: HuggingFace API -> Ollama -> Heuristic.
"""

import os
import sys
import json
import logging
from typing import Literal, Dict, Any, Optional
from dataclasses import dataclass
from pydantic import BaseModel, Field, ValidationError
import requests

logger = logging.getLogger(__name__)

# Add code directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rule_engine import Decision

# Try to load dotenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Try to import HF client
try:
    from huggingface_hub import InferenceClient
except ImportError:
    InferenceClient = None


class LLMDecision(BaseModel):
    """Pydantic model for validating LLM JSON output."""
    action: Literal['notify', 'digest', 'mute']
    message_type: Literal['personal', 'urgent', 'event', 'payment', 'business_update',
                           'promotion', 'greeting', 'forward', 'spam', 'scam', 'unknown']
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)


class LLMRouter:
    """
    LLM Reasoning Engine with 3-tier fallback:
    1. HuggingFace Inference API (free, requires HF_TOKEN)
    2. Local Ollama (requires running ollama server)
    3. Heuristic classifier (always available)
    """

    def __init__(self):
        self.hf_token = os.environ.get("HF_TOKEN", "")
        self.hf_client = None
        self.ollama_url = "http://localhost:11434/api/generate"
        self.ollama_model = "qwen2.5:3b"

        if self.hf_token and InferenceClient:
            try:
                self.hf_client = InferenceClient(token=self.hf_token)
                logger.info("Initialized HuggingFace InferenceClient.")
            except Exception as e:
                logger.warning(f"Failed to initialize HF client: {e}")
        else:
            logger.info("HF_TOKEN not set or huggingface_hub not installed. Using fallback models.")

    def _build_context_summary(self, ctx: Any) -> Dict[str, Any]:
        """Build a serializable context summary for the LLM prompt."""
        return {
            "message_text": getattr(ctx, 'full_text', getattr(ctx, 'message_text', '')),
            "conversation_type": getattr(ctx, 'conversation_type', 'personal'),
            "sender_trust_score": round(getattr(ctx, 'sender_trust_score', 0.5), 2),
            "business_verified": getattr(ctx, 'business_verified', False),
            "business_category": getattr(ctx, 'business_category', 'unknown'),
            "business_domain_mismatch": getattr(ctx, 'business_domain_mismatch', False),
            "business_reports_30d": getattr(ctx, 'business_reports_30d', 0),
            "user_opted_out": getattr(ctx, 'user_opted_out', False),
            "forwarded_count": getattr(ctx, 'forwarded_count', 0),
            "is_in_dnd": getattr(ctx, 'is_in_dnd', False),
            "group_type": getattr(ctx, 'group_type', None),
            "sender_is_group_admin": getattr(ctx, 'sender_is_group_admin', False),
            "user_is_group_member": getattr(ctx, 'user_is_group_member', False),
            "media_type": getattr(ctx, 'media_type', None),
            "has_time_pressure": getattr(ctx, 'has_time_pressure', False),
            "is_promotional": getattr(ctx, 'is_promotional', False),
            "has_payment_signal": getattr(ctx, 'has_payment_signal', False),
            "has_refund_signal": getattr(ctx, 'has_refund_signal', False),
            "has_delivery_signal": getattr(ctx, 'has_delivery_signal', False),
            "has_business_update_signal": getattr(ctx, 'has_business_update_signal', False),
            "has_casual_indicator": getattr(ctx, 'has_casual_indicator', False),
            "is_greeting_text": getattr(ctx, 'is_greeting_text', False),
            "has_chain_forward_markers": getattr(ctx, 'has_chain_forward_markers', False),
            "evidence_message_ids": getattr(ctx, 'evidence_message_ids', []),
            "has_strong_historical_evidence": getattr(ctx, 'has_strong_historical_evidence', False),
        }

    def generate_prompt(self, ctx: Any) -> str:
        """Generate the routing prompt for the LLM."""
        summary = self._build_context_summary(ctx)

        prompt = f"""You are an AI Message Notification Router for WhatsApp. Classify the following incoming message.

## Message Context
{json.dumps(summary, indent=2)}

## Actions (choose one)
- "notify": important enough to interrupt the user now
- "digest": useful but can be shown later
- "mute": low-value, repetitive, unwanted, suspicious, or unsafe

## Message Types (choose one)
personal, urgent, event, payment, business_update, promotion, greeting, forward, spam, scam, unknown

## Decision Rules
- Personalized: consider the user's relationship with the sender
- Trust matters: low trust + suspicious content = mute
- Business messages from verified accounts with user engagement = digest or notify
- Content labels should follow the message intent, not the conversation type alone
- Payment, refund, and delivery cues often mean business_update or payment even in a business thread
- Unverified businesses with domain mismatches = likely scam, mute
- High forwarded count from untrusted senders = mute
- Urgent operational messages from admins = notify
- Generic greetings = digest
- User opted out of promotions = mute promotional content

Return ONLY a valid JSON object:
{{"action": "notify|digest|mute", "message_type": "<type>", "reason": "<brief explanation>", "confidence": <0.0-1.0>}}
"""
        return prompt

    def call_hf(self, prompt: str) -> Optional[LLMDecision]:
        """Try HuggingFace Inference API with fallback models."""
        if not self.hf_client:
            return None

        models = ["mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen2.5-7B-Instruct"]
        for model in models:
            for attempt in range(3):
                try:
                    response = self.hf_client.chat_completion(
                        messages=[{"role": "user", "content": prompt}],
                        model=model,
                        max_tokens=200,
                        temperature=0.1,
                        response_format={"type": "json_object"}
                    )
                    content = response.choices[0].message.content
                    result = self._parse_json(content)
                    if result:
                        return result
                except Exception as e:
                    logger.warning(f"HF API call failed for {model} (attempt {attempt + 1}): {e}")
        return None

    def call_ollama(self, prompt: str) -> Optional[LLMDecision]:
        """Try local Ollama instance."""
        try:
            payload = {
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "format": "json"
            }
            response = requests.post(self.ollama_url, json=payload, timeout=30)
            if response.status_code == 200:
                result_text = response.json().get("response", "")
                return self._parse_json(result_text)
        except requests.exceptions.ConnectionError:
            logger.debug("Ollama not available (connection refused)")
        except Exception as e:
            logger.warning(f"Ollama call failed: {e}")
        return None

    def heuristic_fallback(self, ctx: Any) -> LLMDecision:
        """
        Advanced heuristic classifier using context flags.
        Always available as final fallback.
        """
        text = getattr(ctx, 'full_text', getattr(ctx, 'message_text', '')).lower()
        conv_type = getattr(ctx, 'conversation_type', 'personal')
        sender_trust = getattr(ctx, 'sender_trust_score', 0.50)
        biz_verified = getattr(ctx, 'business_verified', False)
        forwarded = getattr(ctx, 'forwarded_count', 0)
        is_promo = getattr(ctx, 'is_promotional', False)
        has_urgency = getattr(ctx, 'has_time_pressure', False)
        group_type = getattr(ctx, 'group_type', None)
        is_admin = getattr(ctx, 'sender_is_group_admin', False)
        is_member = getattr(ctx, 'user_is_group_member', False)
        user_opted_out = getattr(ctx, 'user_opted_out', False)
        biz_mismatch = getattr(ctx, 'business_domain_mismatch', False)
        biz_reports = getattr(ctx, 'business_reports_30d', 0)
        media_type = getattr(ctx, 'media_type', None)
        payment_signal = getattr(ctx, 'has_payment_signal', False)
        refund_signal = getattr(ctx, 'has_refund_signal', False)
        delivery_signal = getattr(ctx, 'has_delivery_signal', False)
        business_update_signal = getattr(ctx, 'has_business_update_signal', False)
        evidence_ids = getattr(ctx, 'evidence_message_ids', [])

        if evidence_ids and evidence_ids != ['none'] and not getattr(ctx, 'has_strong_historical_evidence', False):
            # Evidence is only a weak hint, but still useful for ambiguous cases.
            if len(evidence_ids) >= 2 and conv_type in ['group', 'business']:
                sender_trust = min(0.95, sender_trust + 0.05)

        # --- Scam/spam signals ---
        if not biz_verified and biz_mismatch and biz_reports > 10:
            return LLMDecision(action="mute", message_type="scam",
                               reason="Unverified business with domain mismatch and reports.",
                               confidence=0.75)

        if getattr(ctx, 'contains_prompt_injection', False) or getattr(ctx, 'contains_credential_phishing', False):
            return LLMDecision(action="mute", message_type="scam",
                               reason="Risky content or prompt manipulation detected.",
                               confidence=0.82)

        if sender_trust < 0.30 and forwarded >= 3:
            return LLMDecision(action="mute", message_type="spam",
                               reason="Low trust sender with high forward count.",
                               confidence=0.70)

        # --- Promotional ---
        if is_promo and user_opted_out:
            return LLMDecision(action="mute", message_type="promotion",
                               reason="Promotional content from opted-out business.",
                               confidence=0.75)

        if is_promo and conv_type == 'business':
            if biz_verified and sender_trust >= 0.50:
                return LLMDecision(action="digest", message_type="promotion",
                                   reason="Promotional content from verified business with user engagement.",
                                   confidence=0.65)
            else:
                return LLMDecision(action="mute", message_type="promotion",
                                   reason="Promotional content from unverified or low-trust business.",
                                   confidence=0.65)

        # --- Business updates ---
        if conv_type == 'business' and biz_verified:
            if payment_signal or refund_signal:
                return LLMDecision(action="notify", message_type="payment",
                                   reason="Payment or refund signal from verified business.",
                                   confidence=0.70)

            if delivery_signal:
                return LLMDecision(action="digest", message_type="business_update",
                                   reason="Delivery or pickup update from verified business.",
                                   confidence=0.66)

            if business_update_signal:
                return LLMDecision(action="digest", message_type="business_update",
                                   reason="General business update from verified business.",
                                   confidence=0.62)

        if conv_type == 'business' and business_update_signal:
            if payment_signal or refund_signal:
                return LLMDecision(action="notify", message_type="payment",
                                   reason="Business message contains payment or refund language.",
                                   confidence=0.68)

            if sender_trust >= 0.45 or getattr(ctx, 'has_strong_historical_evidence', False):
                return LLMDecision(action="digest", message_type="business_update",
                                   reason="Business update/review message from a reasonably trusted sender.",
                                   confidence=0.60)

            if has_urgency:
                return LLMDecision(action="notify", message_type="business_update",
                                   reason="Urgent update from verified business.",
                                   confidence=0.65)

            return LLMDecision(action="digest", message_type="business_update",
                               reason="Update from verified business, not urgent.",
                               confidence=0.60)

        # --- Group messages ---
        if conv_type == 'group':
            if is_admin and has_urgency:
                return LLMDecision(action="notify", message_type="urgent",
                                   reason="Urgent message from group admin.",
                                   confidence=0.70)

            if payment_signal or refund_signal:
                if has_urgency or is_admin:
                    return LLMDecision(action="notify", message_type="payment",
                                       reason="Payment or refund request in a time-sensitive group message.",
                                       confidence=0.74)
                return LLMDecision(action="digest", message_type="payment",
                                   reason="Payment or refund message in a trusted group.",
                                   confidence=0.66)

            if is_admin and group_type in ['society', 'school_group', 'coworker']:
                return LLMDecision(action="notify", message_type="event",
                                   reason="Admin message in important group.",
                                   confidence=0.65)

            # Event keywords
            event_keywords = ['meeting', 'event', 'schedule', 'plan', 'gathering',
                              'function', 'ceremony', 'celebration']
            if any(kw in text for kw in event_keywords):
                return LLMDecision(action="digest", message_type="event",
                                   reason="Group message about an event or gathering.",
                                   confidence=0.60)

            if is_member:
                return LLMDecision(action="digest", message_type="personal",
                                   reason="Group message from a group user is member of.",
                                   confidence=0.55)

        # --- Personal messages ---
        if conv_type == 'personal':
            if payment_signal or refund_signal:
                return LLMDecision(action="notify", message_type="payment",
                                   reason="Personal message contains a payment or refund request.",
                                   confidence=0.66)

            if delivery_signal and has_urgency:
                return LLMDecision(action="notify", message_type="urgent",
                                   reason="Personal delivery message has strong time pressure.",
                                   confidence=0.68)

            if delivery_signal:
                return LLMDecision(action="digest", message_type="business_update",
                                   reason="Personal message contains a delivery or pickup update.",
                                   confidence=0.60)

            if has_urgency:
                return LLMDecision(action="notify", message_type="urgent",
                                   reason="Personal message with urgency signals.",
                                   confidence=0.65)

            if sender_trust >= 0.60:
                return LLMDecision(action="notify", message_type="personal",
                                   reason="Personal message from a trusted sender.",
                                   confidence=0.65)

            if sender_trust >= 0.40:
                return LLMDecision(action="digest", message_type="personal",
                                   reason="Personal message from moderately trusted sender.",
                                   confidence=0.55)

        # --- Default ---
        if sender_trust >= 0.50:
            return LLMDecision(action="digest", message_type="unknown",
                               reason="Message from moderately trusted sender, routing to digest.",
                               confidence=0.45)

        return LLMDecision(action="digest", message_type="unknown",
                           reason="Ambiguous message, defaulting to digest for safety.",
                           confidence=0.40)

    def _parse_json(self, text: str) -> Optional[LLMDecision]:
        """Parse JSON from LLM response with retry."""
        for attempt in range(3):
            try:
                start_idx = text.find('{')
                end_idx = text.rfind('}')
                if start_idx != -1 and end_idx != -1:
                    json_str = text[start_idx:end_idx + 1]
                    data = json.loads(json_str)
                    return LLMDecision(**data)
            except (json.JSONDecodeError, ValidationError) as e:
                logger.debug(f"JSON parsing attempt {attempt + 1} failed: {e}")
        return None

    def route_message(self, ctx: Any) -> Decision:
        """
        Route a single message through the 3-tier LLM pipeline.
        Returns a Decision dataclass.
        """
        prompt = self.generate_prompt(ctx)

        # Tier 1: Try HuggingFace API
        llm_decision = self.call_hf(prompt)
        rule_name = "LLM_HuggingFace"

        # Tier 2: Try Ollama
        if not llm_decision:
            llm_decision = self.call_ollama(prompt)
            rule_name = "LLM_Ollama"

        # Tier 3: Heuristic fallback (always works)
        if not llm_decision:
            llm_decision = self.heuristic_fallback(ctx)
            rule_name = "LLM_Heuristic"

        return Decision(
            action=llm_decision.action,
            message_type=llm_decision.message_type,
            reason=llm_decision.reason,
            confidence=llm_decision.confidence,
            rule_name=rule_name
        )
