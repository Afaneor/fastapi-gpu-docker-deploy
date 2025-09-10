from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
import io
import logging
from pydantic import BaseModel, Field
from services.ml_service import ml_service

logger = logging.getLogger(__name__)
ml_router = APIRouter()


# Pydantic модели для запросов и ответов
class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    source_lang: str = Field(default="en", pattern="^(en|ru)$")
    target_lang: str = Field(default="ru", pattern="^(en|ru)$")


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


class OCRResponse(BaseModel):
    text: str
    processing_time_ms: float
    device: str


class TranslateResponse(BaseModel):
    original_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    processing_time_ms: float


class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    score: float
    processing_time_ms: float


class ModelInfoResponse(BaseModel):
    device: str
    models_loaded: bool
    available_features: list[str]
    gpu_name: str | None = None
    gpu_memory_allocated: str | None = None
    gpu_memory_cached: str | None = None


# Endpoints
@ml_router.post("/ocr", response_model=OCRResponse)
async def extract_text_from_image(
    file: UploadFile = File(..., description="Image file to extract text from")
):
    """
    Распознавание текста с изображения (OCR).

    Supports: JPG, PNG, BMP formats
    Max size: 10MB
    """
    # Проверка типа файла
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail=f"File must be an image, got {file.content_type}"
        )

    # Проверка размера файла (макс 10MB)
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File size must be less than 10MB"
        )

    try:
        # Открываем изображение
        image = Image.open(io.BytesIO(contents))

        image = image.convert('RGB')

        # Распознаем текст
        result = ml_service.extract_text(image)

        return OCRResponse(**result)

    except Exception as e:
        logger.error(f"OCR error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process image: {str(e)}"
        )


@ml_router.post("/translate", response_model=TranslateResponse)
async def translate_text(request: TranslateRequest):
    """
    Перевод текста между языками.

    Supported pairs:
    - en -> ru (English to Russian)
    - ru -> en (Russian to English)
    """
    if request.source_lang == request.target_lang:
        raise HTTPException(
            status_code=400,
            detail="Source and target languages must be different"
        )

    try:
        result = ml_service.translate_text(
            request.text,
            request.source_lang,
            request.target_lang
        )

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        return TranslateResponse(**result)

    except Exception as e:
        logger.error(f"Translation error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Translation failed: {str(e)}"
        )


@ml_router.post("/sentiment", response_model=SentimentResponse)
async def analyze_sentiment(request: SentimentRequest):
    """
    Анализ тональности текста (позитивный/негативный/нейтральный).

    Works best with Russian text.
    """
    try:
        result = ml_service.analyze_sentiment(request.text)
        return SentimentResponse(**result)

    except Exception as e:
        logger.error(f"Sentiment analysis error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Sentiment analysis failed: {str(e)}"
        )


@ml_router.post("/ocr-translate")
async def ocr_and_translate(
    file: UploadFile = File(...),
    target_lang: str = "ru"
):
    """
    Комбинированный endpoint: OCR + перевод.

    Извлекает текст из изображения и сразу переводит его.
    """
    # Сначала OCR
    ocr_result = await extract_text_from_image(file)

    # Затем перевод
    if ocr_result.text:
        translate_request = TranslateRequest(
            text=ocr_result.text,
            source_lang="en",
            target_lang=target_lang
        )
        translate_result = await translate_text(translate_request)

        return {
            "original_text": ocr_result.text,
            "translated_text": translate_result.translated_text,
            "ocr_time_ms": ocr_result.processing_time_ms,
            "translation_time_ms": translate_result.processing_time_ms,
            "total_time_ms": ocr_result.processing_time_ms + translate_result.processing_time_ms
        }

    return {
        "original_text": "",
        "translated_text": "",
        "message": "No text found in image"
    }


@ml_router.get("/health", response_model=ModelInfoResponse)
async def health_check():
    """
    Проверка состояния ML сервиса и информация о моделях.
    """
    try:
        info = ml_service.get_model_info()
        return ModelInfoResponse(**info)
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        raise HTTPException(
            status_code=503,
            detail=f"ML service unhealthy: {str(e)}"
        )


@ml_router.post("/batch/translate")
async def batch_translate(texts: list[TranslateRequest]):
    """
    Batch перевод нескольких текстов.
    """
    if len(texts) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 texts per batch"
        )

    results = []
    for text_request in texts:
        try:
            result = ml_service.translate_text(
                text_request.text,
                text_request.source_lang,
                text_request.target_lang
            )
            results.append(result)
        except Exception as e:
            results.append({"error": str(e)})

    return {"results": results}
