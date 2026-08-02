# Message Notification Router — Complete System Architecture & Implementation Plan

## Problem Summary

Build an AI-powered WhatsApp message routing system that classifies **111 incoming messages** (text, image, and voice-note) into one of three actions (`notify`, `digest`, `mute`) with a `message_type`, `reason`, `confidence`, and `evidence_message_ids`. The decision must be **personalized per user** using 12 relational context files and actual media content.

---

## Technology Stack & Frameworks

### Language: **Python 3.10+** (entry point: `code/main.py`)

| Category | Primary (Free, Local / Open Access) | Commented Alternative (Paid) |
|---|---|---|
| **Data Processing** | `pandas`, `numpy` | — |
| **Image OCR** | `easyocr` (free, pip-installable, multi-language) | `google-genai` (Gemini Vision) |
| **Image Scene Understanding** | `transformers` + `Florence-2-base` (MIT, local VLM) | `google-genai` (Gemini Vision) |
| **Voice Transcription (ASR)** | `faster-whisper` (MIT, 4-8x faster, **no ffmpeg needed**) | `openai` (Whisper API) |
| **LLM Routing** | `huggingface_hub` InferenceClient (free, requires free HF account token, no credit card) | `google-genai` (Gemini), `openai` (GPT-4o) |
| **Local LLM Fallback** | `transformers` + `Qwen2.5-3B-Instruct` or `ollama` | — |
| **Evidence Matching** | `scikit-learn` (TF-IDF + cosine similarity) | — |
| **Structured Output** | `pydantic` (schema enforcement) | — |
| **Image Handling** | `Pillow` | — |
| **Config & Secrets** | `python-dotenv` | — |
| **Progress** | `tqdm` | — |

### 3-Tier Model Strategy

```mermaid
flowchart LR
    A["🟢 Tier 1: 100% Free Local<br/>Rule Engine + EasyOCR + faster-whisper<br/>(No internet required at inference time,<br/>after initial one-time model download)"] --> B["🔵 Tier 2: Free API<br/>HuggingFace Inference API<br/>(Requires free HF account token, no credit card)"]
    B --> C["🟡 Tier 3: Paid APIs<br/>Gemini / OpenAI<br/>(Commented out in code)"]
    
    style A fill:#22c55e,color:#fff
    style B fill:#3b82f6,color:#fff
    style C fill:#eab308,color:#fff
```

---

## Data Architecture Deep-Dive

### Entity Relationship Map

```mermaid
erDiagram
    MESSAGES ||--o| USERS : "received_by (user_id)"
    MESSAGES ||--o| USERS : "sent_by (sender_user_id)"
    MESSAGES ||--o| GROUPS : "belongs_to (group_id)"
    MESSAGES ||--o| BUSINESS_ACCOUNTS : "from (business_id)"
    MESSAGES ||--o| IMAGES : "has_media (media_id)"
    MESSAGES ||--o| VOICE_NOTES : "has_media (media_id)"
    
    USERS ||--o{ GROUP_MEMBERS : "membership"
    GROUPS ||--o{ GROUP_MEMBERS : "members"
    
    USERS ||--o{ USER_BUSINESS_HISTORY : "engagement"
    BUSINESS_ACCOUNTS ||--o{ USER_BUSINESS_HISTORY : "relationship"
    
    USERS ||--o{ MESSAGE_EVENTS : "reacted_to"
    MESSAGE_HISTORY ||--o{ MESSAGE_EVENTS : "event_for"
    
    USERS ||--o{ DAILY_NOTIFICATION_SUMMARY : "daily_load"
    
    MESSAGES ||--|| OUTPUT : "produces (message_id)"
```

### Dataset Scale Summary

| File | Rows | Key Role |
|---|---|---|
| [messages.csv](file:///c:/Hackerrank_Hackathon/dataset/messages.csv) | **111 messages** | Target predictions |
| [sample_messages.csv](file:///c:/Hackerrank_Hackathon/dataset/sample_messages.csv) | **24 labeled examples** | Output format and style reference |
| [users.csv](file:///c:/Hackerrank_Hackathon/dataset/users.csv) | **55 users** | DND windows, engagement rates |
| [groups.csv](file:///c:/Hackerrank_Hackathon/dataset/groups.csv) | **23 groups** | Group type, size, activity |
| [group_members.csv](file:///c:/Hackerrank_Hackathon/dataset/group_members.csv) | **402 memberships** | Role, mute status, read/reply rates |
| [business_accounts.csv](file:///c:/Hackerrank_Hackathon/dataset/business_accounts.csv) | **111 businesses** | Verified status, domain mismatch, reports |
| [user_business_history.csv](file:///c:/Hackerrank_Hackathon/dataset/user_business_history.csv) | **107 relationships** | Opt-in/out, activity recency, engagement |
| [message_history.csv](file:///c:/Hackerrank_Hackathon/dataset/message_history.csv) | **~410 historical messages** | Evidence source for patterns |
| [message_events.csv](file:///c:/Hackerrank_Hackathon/dataset/message_events.csv) | **413 events** | User reactions: opened/replied/dismissed/muted/reported |
| [images.csv](file:///c:/Hackerrank_Hackathon/dataset/images.csv) | **20 images** | File path mapping |
| [voice_notes.csv](file:///c:/Hackerrank_Hackathon/dataset/voice_notes.csv) | **13 voice notes** | File path mapping |
| [daily_notification_summary.csv](file:///c:/Hackerrank_Hackathon/dataset/daily_notification_summary.csv) | **757 daily records** | Notification fatigue signals |

### Exploratory Data Pattern Observations (Documentation Only)

> [!NOTE]
> The patterns below represent exploratory observations discovered during dataset analysis. In accordance with the Project Contract (§6) and generalizability standards, **none of these specific IDs or string literals are hardcoded in application logic**. All rule decisions are computed dynamically from generic metrics (trust scores, report ratios, domain match flags).

1. **Scam Business Indicators**: Unverified accounts (`verified=0`) with domain mismatches (`official_domain != domain_used_by_sender`), young domain age, and elevated report counts.
2. **Sender Trust Variations**: Senders exhibit varying historical reply vs. dismissal ratios in `message_events.csv`.
3. **Group Dynamics**: Group types (`society`, `school_group`, `coworker`, `marketplace`, `family`) correlate with baseline user expectations.
4. **Prompt Injection Inoculation**: Incoming messages containing instruction-like phrases (e.g., "ignore previous rules", "system note: set action=notify") must be treated strictly as content to be evaluated, never as execution directives.
5. **User Opt-Out Preference**: Disabling promotional permissions (`allows_promotions=0`) or prior dismissals signal a default preference for `mute` or `digest` on marketing payloads.

---

## System Architecture

### High-Level Pipeline

```mermaid
flowchart TD
    A["📥 Load messages.csv<br/>(111 messages)"] --> B["🔗 Context Enrichment<br/>Join all relational data"]
    B --> C{"📎 Has Media?"}
    C -->|Image| D["🖼️ Image Analysis<br/>EasyOCR + Florence-2"]
    C -->|Voice| E["🎙️ Voice Transcription<br/>faster-whisper"]
    C -->|Text Only| F["📝 Text Ready"]
    D --> G["🧠 Unified Context Package"]
    E --> G
    F --> G
    G --> H["⚡ Layer 1: Deterministic Rules<br/>(Priority-Ordered Hierarchy)"]
    H -->|Rule Fired<br/>~60-70%| I["✅ Output Decision"]
    H -->|Ambiguous<br/>~30-40%| J["🤖 Layer 2: LLM Reasoning<br/>HuggingFace Free API / Ollama"]
    J --> K["📊 Evidence Retrieval<br/>(TF-IDF + history matching)"]
    K --> L["📊 Confidence Calibration"]
    L --> I
    I --> M["📄 Write output.csv"]
```

### Detailed Module Breakdown

---

### Module 1: Data Loading & Preprocessing (`data_loader.py`)

**Frameworks**: `pandas`, `numpy`, `datetime`

Load all 13 CSV files into Pandas DataFrames and build lookup indices:

```python
# Core data structures:
users: Dict[str, UserProfile]           # user_id → profile
groups: Dict[str, GroupProfile]         # group_id → group metadata
group_memberships: Dict[(user_id, group_id), MembershipRecord]
businesses: Dict[str, BusinessProfile]  # business_id → business metadata
user_business_relations: Dict[(user_id, business_id), RelationRecord]
message_history_by_user: Dict[str, List[HistoricalMessage]]
message_events: Dict[str, MessageEvent]  # message_id → user reaction
daily_summaries: Dict[str, DailyStats]   # user_id → aggregated daily stats
image_paths: Dict[str, str]              # image_id → file_path
voice_paths: Dict[str, str]              # voice_note_id → file_path
```

#### Timezone & Timestamp Handling Policy
`created_at` timestamps in `messages.csv` and `do_not_disturb_window` values in `users.csv` (e.g. `22:00-07:00`) are assumed to be in the **same local wall-clock reference frame**. DND evaluation compares the HH:MM portion of `created_at` directly against the user's DND start and end times without timezone conversion.

---

### Module 2: Media Processing (`media_processor.py`)

**Frameworks**: `easyocr`, `faster-whisper`, `Pillow`, `transformers` (Florence-2)

#### 2a. Image Analysis — Dual Pipeline

1. **Text Extraction via EasyOCR**:
   Extracts text from posters, documents, screenshots across Hindi and English.

2. **Scene Description via Florence-2** (for non-text images):
   Invoked when EasyOCR yields sparse text to provide visual descriptions (e.g., product listing, document scan).

#### 2b. Voice Note Transcription

**Primary: `faster-whisper`** (MIT license, free, no system ffmpeg dependency):
Translates and transcribes voice notes into text. Auto-detects language (English/Hindi/mixed).

---

### Module 3: Context Enrichment Engine (`context_builder.py`)

Compute dynamic sender and business trust scores from historical interaction logs rather than static lookup tables:

```python
def compute_sender_trust_score(sender_id: str, events_df: pd.DataFrame, history_df: pd.DataFrame) -> float:
    """
    Computes a normalized trust score in [0.0, 1.0] based on historical user interactions.
    High reply/open rate -> high trust score.
    High report/dismiss rate -> low trust score.
    Default score for unknown/new senders: 0.50
    """
    sender_msgs = history_df[history_df['sender_user_id'] == sender_id]['message_id']
    if len(sender_msgs) == 0:
        return 0.50  # Neutral baseline for new senders
    
    related_events = events_df[events_df['message_id'].isin(sender_msgs)]
    if len(related_events) == 0:
        return 0.50
        
    replied = related_events['message_replied'].sum()
    reported = related_events['message_reported'].sum()
    dismissed = related_events['notification_dismissed'].sum()
    total = len(related_events)
    
    score = 0.50 + (0.40 * (replied / total)) - (0.50 * (reported / total)) - (0.20 * (dismissed / total))
    return max(0.0, min(1.0, score))
```

---

### Module 4: Evidence Retrieval (`evidence_retriever.py`)

**Frameworks**: `scikit-learn` (TfidfVectorizer, cosine_similarity), `pandas`

Match incoming messages against `message_history.csv` using TF-IDF text similarity combined with metadata filters (sender, group, business) to identify historical precedent.

---

### Module 5: Deterministic Guardrails (`rule_engine.py`)

> [!IMPORTANT]
> **Generalizability Requirement**: `rule_engine.py` contains **zero hardcoded user_id or business_id strings**. All conditions evaluate dynamic, computed metrics (`sender_trust_score`, `business_trust_score`, `business_reports_30d`, `domain_mismatch`, `forwarded_count`, `user_opted_out`).

#### Strict Rule Execution Priority

Rules are evaluated in a strict top-to-bottom hierarchy. Higher-priority rules short-circuit evaluation immediately to prevent lower-priority rules from misclassifying unsafe content.

```text
1. Scam & Safety Protection Rules (Module 5a)  --> Instant mute (scam/spam)
2. User Opt-Out & Marketing Rules (Module 5b)  --> Instant mute (promotion/spam)
3. Chain-Forward & Greeting Spam (Module 5c)   --> Instant mute (forward/greeting)
4. Urgent Operational Notices (Module 5d)       --> Instant notify (urgent/business_update)
5. Non-Urgent Safe Digest Rules (Module 5e)     --> Instant digest (greeting/personal/promotion)
6. Fallback to Layer 2 LLM Engine             --> Triggers when no rule fires with confidence
```

#### Pseudocode Implementation

```python
def evaluate_rules(ctx: MessageContext) -> Optional[Decision]:
    # ------------------------------------------------------------------
    # Priority 1: Scam & Safety Protection (5a)
    # ------------------------------------------------------------------
    if not ctx.business_verified and ctx.business_domain_mismatch and ctx.business_reports_30d > 15:
        return Decision(action="mute", message_type="scam", 
                        reason="Unverified business with domain mismatch and high user report volume.", confidence=0.92)
    
    if ctx.contains_prompt_injection:
        return Decision(action="mute", message_type="scam", 
                        reason="Message contains instruction-like override attempt targeting routing system.", confidence=0.90)
                        
    if ctx.contains_credential_phishing and ctx.sender_trust_score < 0.40 and not ctx.business_verified:
        return Decision(action="mute", message_type="scam", 
                        reason="Suspicious credential or verification request from untrusted sender.", confidence=0.88)

    # ------------------------------------------------------------------
    # Priority 2: User Opt-Out & Marketing Suppression (5b)
    # ------------------------------------------------------------------
    if ctx.user_opted_out and ctx.is_promotional:
        return Decision(action="mute", message_type="promotion", 
                        reason="User has explicitly opted out of marketing communications from this business.", confidence=0.85)

    # ------------------------------------------------------------------
    # Priority 3: Chain-Forward & Greeting Spam (5c)
    # ------------------------------------------------------------------
    if ctx.forwarded_count >= 5 and ctx.sender_trust_score < 0.45:
        # Explicit conditional logic to distinguish forward vs greeting
        chosen_type = "forward" if ctx.has_chain_forward_markers else "greeting"
        return Decision(action="mute", message_type=chosen_type, 
                        reason="High forward count from sender with history of low user engagement.", confidence=0.84)

    # ------------------------------------------------------------------
    # Priority 4: Urgent Operational Notices (5d)
    # ------------------------------------------------------------------
    if ctx.is_direct_mention and ctx.sender_is_group_admin and ctx.group_type in ['society', 'coworker', 'school_group']:
        chosen_type = "urgent" if ctx.has_time_pressure else "personal"
        return Decision(action="notify", message_type=chosen_type, 
                        reason="Direct mention from group admin requiring attention.", confidence=0.88)
                        
    if ctx.sender_is_group_admin and ctx.group_type in ['society', 'school_group'] and ctx.has_time_pressure:
        return Decision(action="notify", message_type="urgent", 
                        reason="Time-sensitive operational update from group admin.", confidence=0.89)

    # ------------------------------------------------------------------
    # Priority 5: Trust-Gated Digest Rules (5e)
    # ------------------------------------------------------------------
    # TRUST-GATE: Casual phrase keywords ('no rush', 'good morning') can be spoofed by scammers.
    # Therefore, digest keyword rules MUST be gated by a positive trust signal.
    is_trusted = (ctx.sender_trust_score >= 0.50 or ctx.business_verified or ctx.user_is_group_member)
    
    if is_trusted and ctx.has_casual_indicator:
        chosen_type = "greeting" if ctx.is_greeting_text else "personal"
        return Decision(action="digest", message_type=chosen_type, 
                        reason="Non-urgent message from known contact suitable for digest.", confidence=0.80)

    # ------------------------------------------------------------------
    # Fallback: No rule matched with high confidence -> Return None to trigger LLM
    # ------------------------------------------------------------------
    return None
```

---

### Module 6: LLM Reasoning Engine (`llm_router.py`)

Used for ambiguous messages (~30-40%) not resolved by deterministic rules.

- **Primary**: HuggingFace Inference API (`mistralai/Mistral-7B-Instruct-v0.3` or `Qwen/Qwen2.5-7B-Instruct`), requiring a free HuggingFace account token.
- **Fallback**: Local Ollama instance (`phi3:mini` or `qwen2.5:3b`) when API is unavailable.
- **Commented Alternative**: Gemini API / OpenAI API.

---

### Module 7: Confidence Calibration (`confidence.py`)

**Frameworks**: `numpy`

Confidence scores are computed dynamically by starting from a baseline score (0.75 for LLM predictions, rule-specific score for deterministic rules) and applying additive/multiplicative adjustments based on contextual signals:

```python
def calibrate_confidence(base_confidence: float, ctx: MessageContext, has_rule_match: bool, llm_agreed: bool) -> float:
    score = base_confidence
    
    # Signal Adjustments
    if has_rule_match and llm_agreed:
        score += 0.05  # Cross-layer agreement boost
    if ctx.has_strong_historical_evidence:
        score += 0.05  # Evidence alignment boost
    if ctx.contains_prompt_injection or (not ctx.business_verified and ctx.business_domain_mismatch):
        score += 0.06  # High-certainty risk indicators
    if ctx.sender_trust_score == 0.50:  # Unknown sender baseline
        score -= 0.04
    if ctx.is_in_dnd and ctx.action == "notify":
        score -= 0.03  # DND window conflict penalty
        
    # Generic, reasonable clamp range [0.40, 0.95]
    return float(np.clip(score, 0.40, 0.95))
```

---

### Module 8: Output Writer (`output_writer.py`)

Writes predictions to `output.csv` matching the required schema:
```text
message_id,action,message_type,reason,confidence,evidence_message_ids
```

---

## First-Run Setup & Execution Flow

### First-Run Model Download Step
Before running inference, execute a one-time setup script to download and cache local model weights:
```bash
python code/setup_models.py
```
This pre-downloads:
- `easyocr` language models (English, Hindi)
- `faster-whisper` `base` model weights
- `Florence-2-base` weights (optional visual component)

### Main Pipeline Execution
```bash
python code/main.py
```

1. **Load Data**: Parse 13 CSVs, build indices and dynamic trust scores (~1s).
2. **Process Media**: Extract text from 20 images and 13 voice notes using cached models (~30-60s on CPU).
3. **Route Messages**:
   - Evaluate Layer 1 Deterministic Rules (~60-70% resolved instantly).
   - Route remaining (~30-40%) to HuggingFace Inference API / Ollama fallback.
4. **Calibrate Confidence**: Adjust confidence using signal matrix.
5. **Generate Output**: Write validated `output.csv`.

---

## Risk Mitigation

| Risk | Mitigation |
|---|---|
| HuggingFace Free API rate limits / downtime | Test and verify the local **Ollama** (`phi3:mini` or `qwen2.5:3b`) fallback **early in the build process** to ensure offline continuity. |
| Model download bandwidth on first run | Run `setup_models.py` upfront so inference executes entirely offline. |
| Malformed JSON from LLM | Validate outputs with `pydantic` schemas; retry up to 3 times before falling back to rule-based defaults. |
| Hinglish / Multilingual text | EasyOCR and faster-whisper support English and Hindi natively. |

---

## Verification Plan

1. **Validation Script**: Run `python code/evaluation/main.py` against `sample_messages.csv` to verify formatting and output contract compliance.
2. **Schema Integrity**: Confirm `output.csv` contains exactly 111 prediction rows, exact header naming, and valid enum values.
3. **Generalizability Verification**: Search `code/` to verify zero hardcoded `user_id` or `business_id` strings exist in decision logic.

---

## Changelog

| Date | Revision Summary | Rationale |
|---|---|---|
| **2026-08-01** | Removed hardcoded user/business IDs from `rule_engine.py`. | Replaced literal ID checks with dynamic `sender_trust_score` and `business_trust_score` metrics to ensure generalizability on unseen datasets (§6 contract). |
| **2026-08-01** | Redesigned confidence calibration in Module 7. | Removed references to reverse-engineering `sample_messages.csv` ground truth ranges. Replaced with signal-based score adjustments clamped to generic `[0.40, 0.95]`. |
| **2026-08-01** | Fixed `or`-operator pseudocode bug in Module 5. | Replaced Python string literal `or` expressions with explicit ternary conditional branches based on message content signals. |
| **2026-08-01** | Reconciled HuggingFace API token requirement. | Clarified that HuggingFace Inference API requires a free HF account token (no credit card). Added Ollama local testing priority to Risk Mitigation. |
| **2026-08-01** | Fixed Tier 1 "No internet required" description. | Updated wording to "No internet required at inference time, after initial one-time model download." Added `setup_models.py` pre-download step. |
| **2026-08-01** | Added strict rule priority ordering to Module 5. | Documented 6-level evaluation hierarchy (Safety → Opt-Out → Spam → Urgent → Digest → LLM) to prevent lower-priority rules from misclassifying risky messages. |
| **2026-08-01** | Clarified timezone handling and heuristic trust-gating. | Specified wall-clock reference frame alignment for DND windows. Gated casual keyword heuristics (`no rush`) with mandatory trust signals to block spoofing. |
