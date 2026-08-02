import json
import os
import time
import logging
from typing import Dict
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

class MediaProcessor:
    """
    Processes media files (images and voice notes) to extract text and descriptions.
    Implements lazy loading for ML models to optimize resource usage.
    """
    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        self.media_output_dir = os.path.join(self.dataset_dir, 'media', 'output')
        os.makedirs(self.media_output_dir, exist_ok=True)
        
        # Lazy loaded models
        self._easyocr_reader = None
        self._whisper_model = None
        self._florence_model = None
        self._florence_processor = None
        self._florence_available = True
        
        # Caches
        self._image_cache: Dict[str, dict] = {}
        self._voice_cache: Dict[str, dict] = {}

    def _write_media_artifacts(self, media_id: str, kind: str, payload: dict) -> None:
        """Write inspectable media processing artifacts to dataset/media/output."""
        base_name = f"{kind}_{media_id}"
        json_path = os.path.join(self.media_output_dir, f"{base_name}.json")
        txt_path = os.path.join(self.media_output_dir, f"{base_name}.txt")

        artifact = {
            'media_id': media_id,
            'kind': kind,
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            **payload,
        }

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(artifact, f, ensure_ascii=False, indent=2)

        if kind == 'image':
            text = [
                f"media_id: {media_id}",
                f"kind: {kind}",
                f"source_file: {payload.get('source_file', '')}",
                f"ocr_text: {payload.get('ocr_text', '')}",
                f"scene_description: {payload.get('scene_description', '')}",
            ]
        else:
            text = [
                f"media_id: {media_id}",
                f"kind: {kind}",
                f"source_file: {payload.get('source_file', '')}",
                f"language: {payload.get('language', '')}",
                f"transcription: {payload.get('transcription', '')}",
            ]

        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(text).strip() + '\n')
        
    def _load_easyocr(self):
        """Lazy load EasyOCR for Hindi and English."""
        if self._easyocr_reader is None:
            logger.info("Loading EasyOCR model...")
            import easyocr
            self._easyocr_reader = easyocr.Reader(['en', 'hi'], gpu=False)
        return self._easyocr_reader
        
    def _load_whisper(self):
        """Lazy load faster-whisper."""
        if self._whisper_model is None:
            logger.info("Loading faster-whisper model...")
            from faster_whisper import WhisperModel
            self._whisper_model = WhisperModel('base', device='cpu', compute_type='int8')
        return self._whisper_model
        
    def _load_florence(self):
        """Lazy load Florence-2. Graceful fallback if unavailable."""
        if self._florence_model is None and self._florence_available:
            logger.info("Loading Florence-2 model...")
            try:
                from transformers import AutoModelForCausalLM, AutoProcessor
                self._florence_processor = AutoProcessor.from_pretrained('microsoft/Florence-2-base', trust_remote_code=True)
                self._florence_model = AutoModelForCausalLM.from_pretrained('microsoft/Florence-2-base', trust_remote_code=True)
            except Exception as e:
                logger.warning(f"Failed to load Florence-2 model: {e}. Falling back to generic description.")
                self._florence_available = False
        return self._florence_model, self._florence_processor

    def process_image(self, media_id: str, file_path: str = None) -> dict:
        """
        Extracts text from an image using EasyOCR and generates a scene description
        using Florence-2 if text is sparse (< 10 chars).
        """
        cache_key = media_id
        if cache_key in self._image_cache:
            return self._image_cache[cache_key]
            
        result = {'ocr_text': '', 'scene_description': ''}
        
        if not file_path:
            logger.error(f"No file path provided for image {media_id}")
            return result
            
        full_path = os.path.join(self.dataset_dir, file_path)
        
        if not os.path.exists(full_path):
            logger.error(f"Image not found: {full_path}")
            return result
            
        try:
            # 1. Text Extraction via EasyOCR
            reader = self._load_easyocr()
            ocr_results = reader.readtext(full_path)
            text_extracted = " ".join([text for _, text, _ in ocr_results])
            result['ocr_text'] = text_extracted
            
            # 2. Scene Description via Florence-2 (if sparse text)
            if len(text_extracted.strip()) < 10:
                model, processor = self._load_florence()
                if model and processor:
                    from PIL import Image
                    image = Image.open(full_path).convert("RGB")
                    prompt = "<MORE_DETAILED_CAPTION>"
                    inputs = processor(text=prompt, images=image, return_tensors="pt")
                    
                    # Generate description
                    generated_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=1024,
                        num_beams=3
                    )
                    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
                    parsed_answer = processor.post_process_generation(generated_text, task=prompt, image_size=(image.width, image.height))
                    result['scene_description'] = parsed_answer.get(prompt, "")
                else:
                    result['scene_description'] = "[Image with minimal text]"
            self._write_media_artifacts(
                media_id=media_id,
                kind='image',
                payload={
                    'source_file': file_path,
                    'ocr_text': result['ocr_text'],
                    'scene_description': result['scene_description'],
                },
            )
        except Exception as e:
            logger.error(f"Error processing image {media_id} ({full_path}): {e}")
            self._write_media_artifacts(
                media_id=media_id,
                kind='image',
                payload={
                    'source_file': file_path,
                    'ocr_text': result['ocr_text'],
                    'scene_description': result['scene_description'],
                    'error': str(e),
                },
            )
            
        self._image_cache[cache_key] = result
        return result
        
    def process_voice(self, media_id: str, file_path: str = None) -> dict:
        """
        Transcribes a voice note using faster-whisper.
        """
        cache_key = media_id
        if cache_key in self._voice_cache:
            return self._voice_cache[cache_key]
            
        result = {'transcription': '', 'language': ''}
        
        if not file_path:
            logger.error(f"No file path provided for voice note {media_id}")
            return result
            
        full_path = os.path.join(self.dataset_dir, file_path)
        
        if not os.path.exists(full_path):
            logger.error(f"Voice note not found: {full_path}")
            return result
            
        try:
            model = self._load_whisper()
            segments, info = model.transcribe(full_path, beam_size=5)
            transcription = " ".join([segment.text for segment in segments])
            
            result['transcription'] = transcription.strip()
            result['language'] = info.language
            self._write_media_artifacts(
                media_id=media_id,
                kind='voice',
                payload={
                    'source_file': file_path,
                    'transcription': result['transcription'],
                    'language': result['language'],
                },
            )
        except Exception as e:
            logger.error(f"Error processing voice note {media_id} ({full_path}): {e}")
            self._write_media_artifacts(
                media_id=media_id,
                kind='voice',
                payload={
                    'source_file': file_path,
                    'transcription': result['transcription'],
                    'language': result['language'],
                    'error': str(e),
                },
            )
            
        self._voice_cache[cache_key] = result
        return result

    def process_all_media(self, messages_df: pd.DataFrame, images_df: pd.DataFrame, voice_notes_df: pd.DataFrame) -> Dict[str, dict]:
        """
        Processes all media from the provided dataframes using tqdm for progress.
        Returns a dictionary mapping media_id -> processed result dict.
        """
        results = {}
        start_time = time.time()
        
        logger.info("Starting batch media processing...")
        
        # Process images
        if not images_df.empty and 'image_id' in images_df.columns and 'file_path' in images_df.columns:
            for _, row in tqdm(images_df.iterrows(), total=len(images_df), desc="Processing Images"):
                media_id = str(row['image_id'])
                file_path = str(row['file_path'])
                results[media_id] = self.process_image(media_id=media_id, file_path=file_path)
                
        # Process voice notes
        if not voice_notes_df.empty and 'voice_note_id' in voice_notes_df.columns and 'file_path' in voice_notes_df.columns:
            for _, row in tqdm(voice_notes_df.iterrows(), total=len(voice_notes_df), desc="Processing Voice Notes"):
                media_id = str(row['voice_note_id'])
                file_path = str(row['file_path'])
                results[media_id] = self.process_voice(media_id=media_id, file_path=file_path)
                
        elapsed = time.time() - start_time
        logger.info(f"Completed media processing in {elapsed:.2f}s")
        
        return results
