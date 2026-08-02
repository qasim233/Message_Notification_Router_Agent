"""
Message Notification Router — Main Pipeline

Entry point: python code/main.py

Orchestrates the 8-module pipeline:
1. Data Loading
2. Media Processing
3. Context Enrichment
4. Evidence Retrieval
5. Deterministic Rules
6. LLM Reasoning
7. Confidence Calibration
8. Output Writing
"""

import os
import sys
import time
import logging

# Ensure code directory is in path
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger('main')


def main():
    """Execute the full Message Notification Router pipeline."""
    pipeline_start = time.time()
    logger.info("=" * 60)
    logger.info("Message Notification Router — Starting Pipeline")
    logger.info("=" * 60)

    # ─── Step 1: Load Data ────────────────────────────────────────
    logger.info("\n[Step 1/7] Loading datasets...")
    step_start = time.time()

    from data_loader import DataLoader

    dataset_dir = os.path.join(PROJECT_ROOT, 'dataset')
    data = DataLoader(dataset_dir=dataset_dir)
    data.load_all()

    num_messages = len(data.messages_df)
    logger.info(f"  Loaded {num_messages} messages to route")
    logger.info(f"  Loaded {len(data.users)} users, {len(data.groups)} groups, {len(data.businesses)} businesses")
    logger.info(f"  Message history: {len(data.message_history_df)} records")
    logger.info(f"  Step 1 completed in {time.time() - step_start:.2f}s")

    # ─── Step 2: Process Media ────────────────────────────────────
    logger.info("\n[Step 2/7] Processing media files...")
    step_start = time.time()

    from media_processor import MediaProcessor

    media_proc = MediaProcessor(dataset_dir=dataset_dir)
    media_results = media_proc.process_all_media(
        messages_df=data.messages_df,
        images_df=data.images_df,
        voice_notes_df=data.voice_notes_df
    )

    num_images = sum(1 for r in media_results.values() if 'ocr_text' in r)
    num_voices = sum(1 for r in media_results.values() if 'transcription' in r)
    logger.info(f"  Processed {num_images} images, {num_voices} voice notes")
    logger.info(f"  Step 2 completed in {time.time() - step_start:.2f}s")

    # ─── Step 3: Build Contexts ───────────────────────────────────
    logger.info("\n[Step 3/7] Building message contexts...")
    step_start = time.time()

    from context_builder import ContextBuilder

    ctx_builder = ContextBuilder(data_loader=data, media_results=media_results)
    contexts = ctx_builder.build_all_contexts(data.messages_df)

    logger.info(f"  Built {len(contexts)} message contexts")
    logger.info(f"  Step 3 completed in {time.time() - step_start:.2f}s")

    # ─── Step 4: Build Evidence Index ─────────────────────────────
    logger.info("\n[Step 4/7] Building evidence retrieval index...")
    step_start = time.time()

    from evidence_retriever import EvidenceRetriever

    evidence_retriever = EvidenceRetriever(
        history_df=data.message_history_df,
        events_df=data.message_events_df
    )

    logger.info(f"  TF-IDF index built from {len(data.message_history_df)} historical messages")
    logger.info(f"  Step 4 completed in {time.time() - step_start:.2f}s")

    # ─── Step 5 & 6: Route Messages ──────────────────────────────
    logger.info("\n[Step 5-6/7] Routing messages (Rules → LLM)...")
    step_start = time.time()

    from rule_engine import evaluate_rules
    from llm_router import LLMRouter
    from confidence import calibrate_confidence

    llm_router = LLMRouter()

    results = []
    rule_resolved = 0
    llm_resolved = 0

    for ctx in contexts:
        # Find evidence
        evidence_ids, has_strong_evidence = evidence_retriever.find_evidence(ctx)
        ctx.has_strong_historical_evidence = has_strong_evidence
        ctx.evidence_message_ids = evidence_ids

        # Format evidence for output
        evidence_str = ";".join(evidence_ids) if evidence_ids and evidence_ids != ['none'] else "none"

        # Try deterministic rules first (Layer 1)
        decision = evaluate_rules(ctx)

        if decision is not None:
            # Rule matched
            rule_resolved += 1
            has_rule_match = True

            # Calibrate confidence
            final_confidence = calibrate_confidence(
                base_confidence=decision.confidence,
                ctx=ctx,
                has_rule_match=True,
                llm_agreed=False,  # No LLM check for rule-resolved messages
                action=decision.action
            )
        else:
            # Route to LLM (Layer 2)
            llm_resolved += 1
            decision = llm_router.route_message(ctx)
            has_rule_match = False

            # Calibrate confidence
            final_confidence = calibrate_confidence(
                base_confidence=decision.confidence,
                ctx=ctx,
                has_rule_match=False,
                llm_agreed=False,
                action=decision.action
            )

        # Build result row
        results.append({
            'message_id': ctx.message_id,
            'action': decision.action,
            'message_type': decision.message_type,
            'reason': decision.reason,
            'confidence': round(final_confidence, 2),
            'evidence_message_ids': evidence_str
        })

    logger.info(f"  Rules resolved: {rule_resolved}/{num_messages} ({rule_resolved/num_messages*100:.1f}%)")
    logger.info(f"  LLM resolved: {llm_resolved}/{num_messages} ({llm_resolved/num_messages*100:.1f}%)")
    logger.info(f"  Step 5-6 completed in {time.time() - step_start:.2f}s")

    # ─── Step 7: Write Output ─────────────────────────────────────
    logger.info("\n[Step 7/7] Writing output.csv...")
    step_start = time.time()

    from output_writer import write_output, validate_output

    output_path = os.path.join(dataset_dir, 'output.csv')
    write_output(results, output_path)

    # Validate
    expected_ids = data.messages_df['message_id'].tolist()
    try:
        validate_output(output_path, expected_ids)
        logger.info(f"  ✓ Output validated: {len(results)} predictions written")
    except ValueError as e:
        logger.error(f"  ✗ Validation failed: {e}")

    logger.info(f"  Step 7 completed in {time.time() - step_start:.2f}s")

    # ─── Summary ─────────────────────────────────────────────────
    total_time = time.time() - pipeline_start
    logger.info("\n" + "=" * 60)
    logger.info("Pipeline Complete!")
    logger.info(f"  Total time: {total_time:.2f}s")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Messages routed: {len(results)}")
    logger.info(f"    - Rule engine: {rule_resolved}")
    logger.info(f"    - LLM/Heuristic: {llm_resolved}")

    # Action distribution
    actions = {}
    for r in results:
        a = r['action']
        actions[a] = actions.get(a, 0) + 1
    logger.info(f"  Action distribution: {dict(sorted(actions.items()))}")

    # Message type distribution
    types = {}
    for r in results:
        t = r['message_type']
        types[t] = types.get(t, 0) + 1
    logger.info(f"  Type distribution: {dict(sorted(types.items()))}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
