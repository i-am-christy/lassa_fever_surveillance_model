"""Turn a tweet as posted into the text the model was trained on (text_ner).

Copied from src/preprocessing/clean_label_lassa.py (normalize_text, ner_text), because
deploy/ is built on its own. tests/test_deploy.py checks the two stay identical.
"""
import html
import re
import unicodedata

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
MENTION_RE = re.compile(r"(?<!\w)@(\w{1,30})")
HASHTAG_RE = re.compile(r"(?<!\w)#(\w+)")
RT_PREFIX_RE = re.compile(r"^\s*RT @\w+:\s*", re.I)
LEADING_MENTIONS_RE = re.compile(r"^(\s*@\w{1,30})+\s*")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F2FF"
    "\U0001F1E6-\U0001F1FF"
    "\U00002B00-\U00002BFF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "\U000020E3"
    "]+",
    flags=re.UNICODE,
)
MULTISPACE_RE = re.compile(r"\s+")
TRAILING_ELLIPSIS_RE = re.compile(r"(…|\.\.\.)\s*$")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")


def normalize_text(raw: str) -> str:
    """Unescape HTML entities, normalise unicode, strip control characters."""
    s = html.unescape(str(raw))
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch)[0] != "C")


def split_hashtag(tag: str) -> str:
    return CAMEL_SPLIT_RE.sub(" ", tag.replace("_", " "))


def ner_text(s: str) -> str:
    """Keeps case, punctuation and the names inside @handles and hashtags."""
    s = RT_PREFIX_RE.sub("", s)
    s = URL_RE.sub(" ", s)
    s = LEADING_MENTIONS_RE.sub("", s)
    s = MENTION_RE.sub(r"\1", s)
    s = HASHTAG_RE.sub(lambda m: split_hashtag(m.group(1)), s)
    s = EMOJI_RE.sub(" ", s)
    s = TRAILING_ELLIPSIS_RE.sub("", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def model_text(raw: str) -> str:
    return ner_text(normalize_text(raw))
