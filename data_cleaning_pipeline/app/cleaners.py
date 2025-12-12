import re
import ftfy
from bs4 import BeautifulSoup


def fix_unicode(text: str) -> str:
    """Fix broken unicode, mojibake, invalid chars."""
    return ftfy.fix_text(text)


def strip_html(text: str) -> str:
    """Remove HTML tags safely."""
    return BeautifulSoup(text, "html.parser").get_text(separator=" ")


def normalize_whitespace(text: str) -> str:
    """Collapse excessive spaces/newlines."""
    return re.sub(r"\s+", " ", text).strip()


def remove_control_chars(text: str) -> str:
    """Remove hidden control characters."""
    return re.sub(r"[\x00-\x1F\x7F]", "", text)


def remove_emojis(text: str) -> str:
    """Remove emoji and pictographic symbols ."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FAFF"
        "\U00002700-\U000027BF"
        "]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub("", text)
