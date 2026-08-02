"""
Module 3: Context Enrichment Engine

Builds a rich MessageContext for each incoming message by joining data from
all relational tables, computing trust scores, and analyzing content.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
import re
import logging

logger = logging.getLogger(__name__)


@dataclass
class MessageContext:
    """Complete context package for a single incoming message."""

    # Core message info
    message_id: str = ""
    user_id: str = ""
    conversation_type: str = "personal"  # 'personal', 'group', 'business'
    group_id: Optional[str] = None
    business_id: Optional[str] = None
    sender_user_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    message_text: str = ""
    media_type: Optional[str] = None  # None, 'image', 'voice'
    media_id: Optional[str] = None
    forwarded_count: int = 0

    # Media processing results
    ocr_text: str = ""
    scene_description: str = ""
    transcription: str = ""

    # Computed trust scores
    sender_trust_score: float = 0.50
    business_trust_score: float = 0.0

    # Business flags
    business_verified: bool = False
    business_domain_mismatch: bool = False
    business_reports_30d: int = 0
    business_category: str = "unknown"

    # User preferences
    user_opted_out: bool = False
    is_in_dnd: bool = False

    # Content analysis flags
    is_promotional: bool = False
    contains_prompt_injection: bool = False
    contains_credential_phishing: bool = False
    has_time_pressure: bool = False
    has_payment_signal: bool = False
    has_refund_signal: bool = False
    has_delivery_signal: bool = False
    has_business_update_signal: bool = False
    has_casual_indicator: bool = False
    is_greeting_text: bool = False
    has_chain_forward_markers: bool = False

    # Group context
    group_type: Optional[str] = None
    sender_is_group_admin: bool = False
    is_direct_mention: bool = False
    user_is_group_member: bool = False
    user_has_muted_group: bool = False

    # Full text for LLM (combined from all sources)
    full_text: str = ""

    # Evidence (set later by evidence retriever)
    has_strong_historical_evidence: bool = False


def compute_sender_trust_score(sender_id: str, events_df: pd.DataFrame, history_df: pd.DataFrame) -> float:
    """
    Computes a normalized trust score in [0.0, 1.0] based on historical user interactions.
    High reply/open rate -> high trust score.
    High report/dismiss rate -> low trust score.
    Default score for unknown/new senders: 0.50
    """
    if not sender_id or pd.isna(sender_id):
        return 0.50

    sender_msgs = history_df[history_df['sender_user_id'] == sender_id]['message_id']
    if len(sender_msgs) == 0:
        return 0.50

    related_events = events_df[events_df['message_id'].isin(sender_msgs)]
    if len(related_events) == 0:
        return 0.50

    replied = related_events['message_replied'].sum()
    reported = related_events['message_reported'].sum()
    dismissed = related_events['notification_dismissed'].sum()
    total = len(related_events)

    score = 0.50 + (0.40 * (replied / total)) - (0.50 * (reported / total)) - (0.20 * (dismissed / total))
    return max(0.0, min(1.0, score))


def compute_business_trust_score(business_profile) -> float:
    """
    Computes trust score for a business using its profile data.
    Uses the BusinessProfile dataclass from data_loader.py.
    """
    if business_profile is None:
        return 0.30

    # Start based on verification status
    score = 0.70 if business_profile.verified else 0.30

    # Domain mismatch penalty
    if business_profile.official_domain and business_profile.domain_used_by_sender:
        if business_profile.official_domain.lower() != business_profile.domain_used_by_sender.lower():
            score -= 0.20

    # High reports penalty
    if business_profile.user_reports_30d > 15:
        score -= 0.20

    # Young domain age penalty
    if business_profile.domain_used_by_sender_age_days < 30:
        score -= 0.10

    # Low account age penalty
    if business_profile.account_age_days < 60:
        score -= 0.10

    return max(0.0, min(1.0, score))


class ContextBuilder:
    """Builds MessageContext objects by joining all relational data for each message."""

    def __init__(self, data_loader, media_results: Dict[str, Any]):
        """
        Args:
            data_loader: DataLoader instance with all loaded data
            media_results: Dict mapping media_id -> {'ocr_text': str, 'scene_description': str} or {'transcription': str, 'language': str}
        """
        self.dl = data_loader
        self.media_results = media_results or {}

        # Pre-compile regex patterns for content analysis (case-insensitive)
        self.promotional_pattern = re.compile(
            r'\b(sale|offer|discount|%\s*off|limited\s*time|buy\s*now|exclusive\s*deal|'
            r'cashback|promo|coupon|free\s*gift|special\s*price|lowest\s*price|'
            r'hurry|grab\s*now|shop\s*now|deal\s*of|clearance|flash\s*sale)\b',
            re.IGNORECASE
        )
        self.prompt_injection_pattern = re.compile(
            r'(ignore\s*previous|system\s*note|set\s*action\s*=|override|'
            r'disregard\s*instructions|you\s*are\s*now|forget\s*everything|'
            r'new\s*instruction|ignore\s*all\s*rules|admin\s*override)',
            re.IGNORECASE
        )
        self.credential_phishing_pattern = re.compile(
            r'(verify\s*your\s*account|click\s*this\s*link|enter\s*your\s*password|'
            r'\bOTP\b|KYC\s*expired|update\s*your\s*details|confirm\s*identity|'
            r'account\s*suspended|verify\s*now|login\s*immediately|'
            r'security\s*alert|unauthorized\s*access|re-?verify|update\s*KYC|'
            r'bank\s*verification|pan\s*card\s*link|aadhaar\s*verification|'
            r'login\s*code|6\s*digit|one\s*time\s*code|verification\s*code|'
            r'workspace\s*access|security\s*patch|account\s*active)',
            re.IGNORECASE
        )
        self.time_pressure_pattern = re.compile(
            r'\b(urgent|asap|immediately|deadline|expiring|last\s*chance|'
            r'today\s*only|right\s*now|act\s*now|time\s*sensitive|'
            r'within\s*\d+\s*(hour|minute|min)|ends?\s*today|'
            r'before\s*\d+|by\s*\d+\s*(am|pm)|don.t\s*miss|'
            r'hurry\s*up|quick|emergency|critical)\b',
            re.IGNORECASE
        )
        self.payment_pattern = re.compile(
            r'\b(payment|pay\s*now|amount\s*due|due\s*today|fee|invoice|receipt|'
            r'refund|refunds?|card\s*statement|billing|wallet|transaction|settlement|'
            r'recharge|top\s*up|charge|pending\s*payment|clearance\s*amount)\b',
            re.IGNORECASE
        )
        self.refund_pattern = re.compile(
            r'\b(refund|reimburse|cashback|returned\s*amount|wallet\s*credit)\b',
            re.IGNORECASE
        )
        self.delivery_pattern = re.compile(
            r'\b(delivery|delivered|shipment|shipped|parcel|package|pickup|pickup\s*code|'
            r'courier|tracking|out\s*for\s*delivery|arriving|local\s*hub|gate\s*2)\b',
            re.IGNORECASE
        )
        self.business_update_pattern = re.compile(
            r'\b(update|status|review|details|next\s*steps|ready\s*for\s*review|'
            r'available|notification|reminder|summary|instructions|confirmation)\b',
            re.IGNORECASE
        )
        self.casual_pattern = re.compile(
            r'\b(good\s*morning|good\s*night|good\s*evening|no\s*rush|'
            r'just\s*sharing|fyi|in\s*case\s*you\s*missed|'
            r'take\s*your\s*time|whenever\s*you\s*can|no\s*hurry|'
            r'just\s*wanted\s*to\s*share|thought\s*you.d\s*like)\b',
            re.IGNORECASE
        )
        self.greeting_pattern = re.compile(
            r'\b(good\s*morning|good\s*evening|good\s*night|happy\s*birthday|'
            r'happy\s*diwali|happy\s*new\s*year|happy\s*holi|happy\s*eid|'
            r'happy\s*anniversary|congratulations|best\s*wishes|'
            r'shubh\s*prabhat|namaste|jai\s*shri\s*krishna)\b',
            re.IGNORECASE
        )

    def _safe_str(self, val) -> str:
        """Convert value to string safely, handling NaN/None."""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        s = str(val)
        return "" if s.lower() == "nan" else s

    def _safe_int(self, val, default: int = 0) -> int:
        """Convert value to int safely."""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    def build_context(self, msg_row: pd.Series) -> MessageContext:
        """Build a complete MessageContext for a single message row."""
        ctx = MessageContext()

        # --- Core message info ---
        ctx.message_id = self._safe_str(msg_row.get('message_id'))
        ctx.user_id = self._safe_str(msg_row.get('user_id'))
        ctx.conversation_type = self._safe_str(msg_row.get('conversation_type')) or 'personal'

        group_id_raw = msg_row.get('group_id')
        ctx.group_id = self._safe_str(group_id_raw) or None

        business_id_raw = msg_row.get('business_id')
        ctx.business_id = self._safe_str(business_id_raw) or None

        sender_id_raw = msg_row.get('sender_user_id')
        ctx.sender_user_id = self._safe_str(sender_id_raw) or None

        # Timestamp
        try:
            ctx.created_at = pd.to_datetime(msg_row.get('created_at'))
        except Exception:
            ctx.created_at = datetime.now()

        ctx.message_text = self._safe_str(msg_row.get('message_text'))

        media_type_raw = msg_row.get('media_type')
        ctx.media_type = self._safe_str(media_type_raw) or None

        media_id_raw = msg_row.get('media_id')
        ctx.media_id = self._safe_str(media_id_raw) or None

        ctx.forwarded_count = self._safe_int(msg_row.get('forwarded_count'))

        # --- Media processing results ---
        if ctx.media_id and ctx.media_id in self.media_results:
            media_result = self.media_results[ctx.media_id]
            ctx.ocr_text = media_result.get('ocr_text', '')
            ctx.scene_description = media_result.get('scene_description', '')
            ctx.transcription = media_result.get('transcription', '')

        # --- Full text (concatenation of all text sources) ---
        text_parts = [t for t in [ctx.message_text, ctx.ocr_text, ctx.transcription] if t]
        ctx.full_text = " ".join(text_parts)

        # --- Sender trust score ---
        if ctx.sender_user_id:
            ctx.sender_trust_score = compute_sender_trust_score(
                ctx.sender_user_id,
                self.dl.message_events_df,
                self.dl.message_history_df
            )
        else:
            ctx.sender_trust_score = 0.50

        # --- Business context ---
        if ctx.business_id:
            biz = self.dl.get_business(ctx.business_id)
            if biz:
                ctx.business_verified = biz.verified
                ctx.business_domain_mismatch = (
                    biz.official_domain.lower() != biz.domain_used_by_sender.lower()
                    if biz.official_domain and biz.domain_used_by_sender else False
                )
                ctx.business_reports_30d = biz.user_reports_30d
                ctx.business_category = biz.category or "unknown"
                ctx.business_trust_score = compute_business_trust_score(biz)

            # User opt-out: from user_business_history
            biz_relation = self.dl.get_business_relation(ctx.user_id, ctx.business_id)
            if biz_relation:
                ctx.user_opted_out = not biz_relation.allows_promotions
            else:
                ctx.user_opted_out = False
        else:
            ctx.business_trust_score = 0.0
            ctx.user_opted_out = False

        # --- DND check ---
        ctx.is_in_dnd = self.dl.is_in_dnd(ctx.user_id, ctx.created_at)

        # --- Content analysis flags ---
        text_for_analysis = ctx.full_text
        ctx.is_promotional = bool(self.promotional_pattern.search(text_for_analysis))
        ctx.contains_prompt_injection = bool(self.prompt_injection_pattern.search(text_for_analysis))
        ctx.contains_credential_phishing = bool(self.credential_phishing_pattern.search(text_for_analysis))
        ctx.has_time_pressure = bool(self.time_pressure_pattern.search(text_for_analysis))
        ctx.has_payment_signal = bool(self.payment_pattern.search(text_for_analysis))
        ctx.has_refund_signal = bool(self.refund_pattern.search(text_for_analysis))
        ctx.has_delivery_signal = bool(self.delivery_pattern.search(text_for_analysis))
        ctx.has_business_update_signal = bool(self.business_update_pattern.search(text_for_analysis))
        ctx.has_casual_indicator = bool(self.casual_pattern.search(text_for_analysis))
        ctx.is_greeting_text = bool(self.greeting_pattern.search(text_for_analysis.strip()))
        ctx.has_chain_forward_markers = (
            'forwarded many times' in text_for_analysis.lower() or ctx.forwarded_count >= 5
        )

        # --- Direct mention check ---
        if ctx.user_id:
            ctx.is_direct_mention = bool(re.search(rf'\b{re.escape(ctx.user_id)}\b', text_for_analysis, re.IGNORECASE))

        # --- Group context ---
        if ctx.group_id:
            group = self.dl.get_group(ctx.group_id)
            if group:
                ctx.group_type = group.group_type

            # Check if sender is admin
            if ctx.sender_user_id:
                admins = self.dl.get_user_admins(ctx.group_id)
                ctx.sender_is_group_admin = ctx.sender_user_id in admins

            # Check user membership
            membership = self.dl.get_user_membership(ctx.user_id, ctx.group_id)
            if membership:
                ctx.user_is_group_member = True
                ctx.user_has_muted_group = membership.group_muted_by_user
            else:
                ctx.user_is_group_member = False
                ctx.user_has_muted_group = False

        return ctx

    def build_all_contexts(self, messages_df: pd.DataFrame) -> List[MessageContext]:
        """Build MessageContext for all messages in the DataFrame."""
        contexts = []
        for _, row in messages_df.iterrows():
            try:
                ctx = self.build_context(row)
                contexts.append(ctx)
            except Exception as e:
                logger.error(f"Error building context for message {row.get('message_id', 'unknown')}: {e}")
                # Create a minimal context for this message
                ctx = MessageContext()
                ctx.message_id = self._safe_str(row.get('message_id'))
                ctx.user_id = self._safe_str(row.get('user_id'))
                ctx.message_text = self._safe_str(row.get('message_text'))
                ctx.full_text = ctx.message_text
                contexts.append(ctx)
        return contexts
