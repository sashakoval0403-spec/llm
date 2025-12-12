from langdetect import detect_langs
from .cleaners import (fix_unicode,strip_html,normalize_whitespace,remove_control_chars,remove_emojis)
from .config import MIN_TOKENS, SUPPORTED_LANGUAGES, LANG_DETECT_PROB_THRESHOLD


class DataCleaningPipeline:
    def clean(self, text: str) -> dict:
        raw = text
        text = fix_unicode(text)
        text = strip_html(text)
        text = remove_emojis(text)
        text = remove_control_chars(text)
        text = normalize_whitespace(text)
        token_count = len(text.split())

        if token_count < MIN_TOKENS:
            return {"status": "filtered", "reason": "too_short", "raw": raw}

        lang_probs = detect_langs(text)
        top_lang = lang_probs[0]

        if top_lang.lang not in SUPPORTED_LANGUAGES:
            return {"status": "filtered", "reason": "non_english", "raw": raw}

        if top_lang.prob < LANG_DETECT_PROB_THRESHOLD:
            return {"status": "filtered", "reason": "low_lang_confidence", "raw": raw}

        token_count = len(text.split())

        if token_count < MIN_TOKENS:
            return {"status": "filtered", "reason": "too_short", "raw": raw}

        return {
            "status": "clean",
            "raw": raw,
            "cleaned": text,
            "tokens": token_count
        }
