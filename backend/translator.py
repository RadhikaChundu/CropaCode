"""
backend/translator.py — Multilingual translation for Indian languages
Uses deep-translator (actively maintained, no httpx conflicts).
"""

from typing import Tuple

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "pa": "Punjabi",
}

# Map display names to language codes
DISPLAY_TO_CODE = {v: k for k, v in SUPPORTED_LANGUAGES.items()}


def detect_language(text: str) -> str:
    """Detect language of input text. Returns language code."""
    try:
        from langdetect import detect, DetectorFactory
        DetectorFactory.seed = 42
        code = detect(text)
        # langdetect returns zh-cn etc., normalize
        code = code.split("-")[0]
        return code if code in SUPPORTED_LANGUAGES else "en"
    except Exception:
        return "en"


def translate_to_english(text: str, source_lang: str) -> str:
    """Translate text from source language to English using deep-translator."""
    if source_lang == "en":
        return text
    try:
        from deep_translator import GoogleTranslator
        translated = GoogleTranslator(source=source_lang, target="en").translate(text)
        return translated if translated else text
    except Exception as e:
        print(f"⚠️  Translation to English failed: {e} — using original text")
        return text


def translate_from_english(text: str, target_lang: str) -> str:
    """Translate English text to target language using deep-translator."""
    if target_lang == "en":
        return text
    try:
        from deep_translator import GoogleTranslator
        translated = GoogleTranslator(source="en", target=target_lang).translate(text)
        return translated if translated else text
    except Exception as e:
        print(f"⚠️  Translation from English failed: {e} — returning English")
        return text


def process_language(question: str, selected_lang: str) -> Tuple[str, str]:
    """
    Process language: detect or use selected, return (english_question, detected_code).
    selected_lang: language code like 'hi', 'ta', or 'auto'
    """
    if selected_lang == "auto" or not selected_lang:
        detected = detect_language(question)
    else:
        detected = selected_lang

    if detected == "en":
        return question, "en"

    english_question = translate_to_english(question, detected)
    return english_question, detected
