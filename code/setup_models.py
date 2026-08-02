"""
Setup script for first-run model downloads.
Downloads and caches all required model weights so inference runs offline.

Usage:
    python code/setup_models.py
"""

import os
import sys


def setup_easyocr():
    """Download EasyOCR language models for English and Hindi."""
    print("[1/3] Downloading EasyOCR models (English + Hindi)...")
    try:
        import easyocr
        reader = easyocr.Reader(['en', 'hi'], gpu=False, verbose=True)
        print("  ✓ EasyOCR models cached successfully.")
        del reader
    except Exception as e:
        print(f"  ✗ EasyOCR setup failed: {e}")
        print("  Install with: pip install easyocr")


def setup_faster_whisper():
    """Download faster-whisper base model weights."""
    print("[2/3] Downloading faster-whisper 'base' model...")
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base", device="cpu", compute_type="int8")
        print("  ✓ faster-whisper model cached successfully.")
        del model
    except Exception as e:
        print(f"  ✗ faster-whisper setup failed: {e}")
        print("  Install with: pip install faster-whisper")


def setup_florence2():
    """Download Florence-2-base model weights (optional)."""
    print("[3/3] Downloading Florence-2-base model (optional, may be large)...")
    try:
        from transformers import AutoModelForCausalLM, AutoProcessor
        model_name = "microsoft/Florence-2-base"
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
        print("  ✓ Florence-2-base model cached successfully.")
        del processor, model
    except Exception as e:
        print(f"  ⚠ Florence-2 setup failed (non-critical): {e}")
        print("  The system will fall back to EasyOCR-only image analysis.")


def main():
    print("=" * 60)
    print("Message Notification Router — First-Run Model Setup")
    print("=" * 60)
    print()
    print("This will download and cache model weights for offline inference.")
    print("This only needs to run once.\n")

    setup_easyocr()
    print()
    setup_faster_whisper()
    print()
    setup_florence2()

    print()
    print("=" * 60)
    print("Setup complete! You can now run: python code/main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
