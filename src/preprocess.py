import re
import unicodedata

# scikit-learn's default token pattern splits Bangla words at vowel signs,
# so match whole runs of the Bangla block (plus ZWNJ/ZWJ) instead.
TOKEN_PATTERN = r"[\u0980-\u09FF\u200c\u200d]+|[A-Za-z0-9]+"

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _HTML.sub(" ", _URL.sub(" ", text))
    return _SPACE.sub(" ", text).strip().lower()


def join_article(headline, content) -> str:
    return clean_text(f"{headline or ''} {content or ''}")
