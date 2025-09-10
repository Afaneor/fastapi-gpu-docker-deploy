import sys

from transformers import (
    pipeline,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
from PIL import Image
import torch
from typing import Optional, Dict, Any
import logging
import time
from functools import lru_cache
import hashlib

logger = logging.getLogger('ml_service')
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler(sys.stdout))


class MLService:
    """Singleton сервис для ML моделей"""
    _instance: Optional['MLService'] = None
    _initialized: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not self._initialized:
            self._initialize_models()
            self._initialized = True

    def _initialize_models(self):
        """Инициализация всех ML моделей"""
        logger.info("🚀 Starting ML models initialization...")
        start_time = time.time()

        # Определяем устройство
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"📱 Using device: {self.device}")

        if self.device == "cuda":
            logger.info(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
            logger.info(
                f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        try:
            # 1. OCR модель для распознавания текста
            logger.info("📝 Loading OCR model...")
            self.ocr_processor = TrOCRProcessor.from_pretrained(
                'microsoft/trocr-large-printed'
            )
            self.ocr_model = VisionEncoderDecoderModel.from_pretrained(
                'microsoft/trocr-large-printed'
            )

            # 2. Модель перевода EN -> RU
            logger.info("🌍 Loading translation model EN->RU...")
            self.translator_en_ru = pipeline(
                "translation",
                model="Helsinki-NLP/opus-mt-en-ru",
                device=0 if self.device == "cuda" else -1
            )

            # 3. Модель перевода RU -> EN
            logger.info("🌍 Loading translation model RU->EN...")
            self.translator_ru_en = pipeline(
                "translation",
                model="Helsinki-NLP/opus-mt-ru-en",
                device=0 if self.device == "cuda" else -1
            )

            # 4. Sentiment анализ
            logger.info("😊 Loading sentiment analysis model...")
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="blanchefort/rubert-base-cased-sentiment",
                device=0 if self.device == "cuda" else -1
            )

            # Переносим модели на GPU если доступно
            if self.device == "cuda":
                self.ocr_model = self.ocr_model.to(self.device)
                logger.info("✅ Models moved to GPU")

            load_time = time.time() - start_time
            logger.info(
                f"✨ All models loaded successfully in {load_time:.2f} seconds")

        except Exception as e:
            logger.error(f"❌ Failed to load models: {str(e)}")
            raise

    def extract_text(self, image: Image.Image) -> Dict[str, Any]:
        """Распознавание текста с изображения"""
        start_time = time.time()

        try:
            # Подготовка изображения
            pixel_values = self.ocr_processor(
                image,
                return_tensors="pt"
            ).pixel_values

            if self.device == "cuda":
                pixel_values = pixel_values.to(self.device)

            generated_ids = self.ocr_model.generate(pixel_values)

            # Декодирование результата
            text = self.ocr_processor.batch_decode(
                generated_ids,
                skip_special_tokens=True
            )[0]

            processing_time = (time.time() - start_time) * 1000

            return {
                "text": text,
                "processing_time_ms": processing_time,
                "device": self.device
            }

        except Exception as e:
            logger.error(f"OCR error: {str(e)}")
            raise

    def translate_text(
        self,
        text: str,
        source_lang: str = "en",
        target_lang: str = "ru"
    ) -> Dict[str, Any]:
        """Перевод текста"""
        start_time = time.time()

        try:
            # Выбираем нужный переводчик
            if source_lang == "en" and target_lang == "ru":
                result = self.translator_en_ru(text, max_length=512)
            elif source_lang == "ru" and target_lang == "en":
                result = self.translator_ru_en(text, max_length=512)
            else:
                return {
                    "error": f"Translation pair {source_lang}->{target_lang} not supported"
                }

            processing_time = (time.time() - start_time) * 1000

            return {
                "original_text": text,
                "translated_text": result[0]['translation_text'],
                "source_lang": source_lang,
                "target_lang": target_lang,
                "processing_time_ms": processing_time
            }

        except Exception as e:
            logger.error(f"Translation error: {str(e)}")
            raise

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Анализ тональности текста"""
        start_time = time.time()

        try:
            result = self.sentiment_analyzer(text)
            processing_time = (time.time() - start_time) * 1000

            return {
                "text": text,
                "sentiment": result[0]['label'],
                "score": result[0]['score'],
                "processing_time_ms": processing_time
            }

        except Exception as e:
            logger.error(f"Sentiment analysis error: {str(e)}")
            raise

    def get_model_info(self) -> Dict[str, Any]:
        """Информация о загруженных моделях"""
        info = {
            "device": self.device,
            "models_loaded": self._initialized,
            "available_features": []
        }

        if self._initialized:
            if hasattr(self, 'ocr_model'):
                info["available_features"].append("ocr")
            if hasattr(self, 'translator_en_ru'):
                info["available_features"].append("translation")
            if hasattr(self, 'sentiment_analyzer'):
                info["available_features"].append("sentiment")

        if self.device == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info[
                "gpu_memory_allocated"] = f"{torch.cuda.memory_allocated(0) / 1e9:.2f} GB"
            info[
                "gpu_memory_cached"] = f"{torch.cuda.memory_reserved(0) / 1e9:.2f} GB"

        return info


# Создаем singleton instance
ml_service = MLService()
