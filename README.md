# Message Notification Router

This repository implements a hybrid routing system for WhatsApp-style messages. It predicts whether each incoming message should be routed as `notify`, `digest`, or `mute`, and also produces a message category, human-readable reason, confidence score, and supporting evidence message IDs.

The core idea is to combine structured context, historical behavior, media understanding, and deterministic rules so that the system can make personalized, explainable decisions instead of treating every incoming message the same.

For the full challenge specification, see [problem_statement.md](problem_statement.md).

## What the system is trying to solve

The task is to decide which messages deserve immediate attention, which should wait for later, and which should be suppressed. This is important because a real messaging stream includes a mix of:

- personal conversations
- family and social updates
- business promotions
- operational notices
- suspicious or scam-like content
- image posts and voice notes

The system uses all of those signals together to make a decision for each incoming message in [dataset/messages.csv](dataset/messages.csv).

## Output format

Each message produces one row in [dataset/output.csv](dataset/output.csv):

| Column | Meaning |
| --- | --- |
| `message_id` | Incoming message identifier |
| `action` | One of `notify`, `digest`, or `mute` |
| `message_type` | Best-fit category such as promotion, scam, business_update, personal, or urgent |
| `reason` | Short explanation for the decision |
| `confidence` | Score from `0` to `1` |
| `evidence_message_ids` | Relevant historical message IDs, or `none` |

## Approach in detail

The solution follows a layered pipeline:

1. Data loading and enrichment
   - The system reads the full dataset from [dataset](dataset), including messages, users, groups, business accounts, message history, message events, and media metadata.
   - This creates a rich context object for every incoming message.

2. Media processing
   - For image messages, the system tries to extract visible text using OCR and may also generate a scene-level description.
   - For voice notes, the system transcribes the audio into text so the routing logic can reason over the content.
   - The resulting media artifacts are saved under [dataset/media/output](dataset/media/output).

3. Context building
   - Each message is enriched with information such as sender trust, business verification, domain mismatch, group type, DND state, promotional signals, and historical engagement patterns.
   - This makes routing more personalized rather than relying purely on the message content itself.

4. Evidence retrieval
   - The system looks for similar historical messages using text similarity and metadata filters.
   - These retrieved examples serve as supporting evidence when explaining the decision.

5. Rule-based routing
   - High-confidence cases are handled first by deterministic rules.
   - Examples include suspicious business behavior, obvious scams, promotional opt-out cases, and urgent operational notices.
   - Rules are prioritized so that safety-critical and clearly low-value messages are routed immediately.

6. Fallback reasoning
   - If no rule fires confidently, the system uses a heuristic or LLM-based fallback to make a reasoned choice.
   - This step gives the system flexibility for ambiguous messages that need context-aware judgment.

7. Confidence calibration and output writing
   - The final confidence score is adjusted based on the strength of the evidence and the routing path.
   - The final predictions are written to the required CSV schema and validated before completion.

## Architecture diagram

```mermaid
flowchart TD
    A[Load datasets from dataset/] --> B[Build in-memory context indexes]
    B --> C{Message type?}
    C -->|Text| D[Use text content directly]
    C -->|Image| E[OCR + image understanding]
    C -->|Voice| F[ASR transcription]
    D --> G[Build enriched message context]
    E --> G
    F --> G
    G --> H[Retrieve historical evidence]
    H --> I[Apply deterministic rules]
    I -->|Rule matched| J[Emit final decision]
    I -->|No strong rule match| K[Run heuristic / LLM fallback]
    K --> J
    J --> L[Calibrate confidence]
    L --> M[Write output.csv]
```

## What each file is doing

### Core pipeline

- [code/main.py](code/main.py): entry point for the full pipeline. It loads the data, processes media, builds contexts, retrieves evidence, routes messages, and writes the final CSV.
- [code/data_loader.py](code/data_loader.py): loads all CSV files and organizes them into useful in-memory structures for users, groups, businesses, history, and events.
- [code/context_builder.py](code/context_builder.py): creates a rich per-message context object with sender, group, business, and behavioral features.
- [code/evidence_retriever.py](code/evidence_retriever.py): finds historical examples that are similar to the current message and provides supporting evidence IDs.
- [code/rule_engine.py](code/rule_engine.py): implements the deterministic routing rules for safety, promotional suppression, spam, urgent notices, and other high-confidence cases.
- [code/llm_router.py](code/llm_router.py): provides LLM-based or heuristic fallback reasoning for ambiguous messages.
- [code/confidence.py](code/confidence.py): adjusts confidence values based on evidence strength, routing path, and decision certainty.
- [code/output_writer.py](code/output_writer.py): writes the predictions in the exact output schema expected by the challenge.

### Media and setup

- [code/media_processor.py](code/media_processor.py): processes image and audio media, extracts OCR/transcription text, and prepares media-derived features.
- [code/setup_models.py](code/setup_models.py): downloads the OCR and transcription model weights needed for offline first-time setup.

### Supporting files

- [requirements.txt](requirements.txt): Python dependencies for data processing, OCR, transcription, similarity matching, and optional LLM integration.
- [implementation_plan.md](implementation_plan.md): notes on the overall architecture and implementation strategy.
- [AGENTS.md](AGENTS.md): workflow and transcript logging rules for coding agents.

## Quick start

### 1. Prerequisites

- Python 3.10 or newer
- A terminal with access to the repository root

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Optional: download model weights

```bash
python code/setup_models.py
```

### 5. Run the pipeline

```bash
python code/main.py
```

This writes predictions to [dataset/output.csv](dataset/output.csv) and stores media analysis artifacts under [dataset/media/output](dataset/media/output).

## Repository layout

```text
.
├── AGENTS.md
├── README.md
├── problem_statement.md
├── requirements.txt
├── code/
├── dataset/
└── implementation_plan.md
```

## Notes

- Secrets and API keys should be managed through environment variables.
- The design favors dynamic, data-driven signals over hardcoded labels.
- Media processing artifacts are preserved for inspection and debugging.
