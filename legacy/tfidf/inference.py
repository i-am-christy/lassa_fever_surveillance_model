import os
import re
import string
from typing import Optional, Dict, Any

import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Optional NLP dependencies are loaded lazily
try:
    import spacy
    _HAS_SPACY = True
except Exception:
    _HAS_SPACY = False

# Fallback: lightweight regex/location list for Nigeria in case spaCy isn't available
NIGERIA_STATES = {
    "abia","adamawa","akwa ibom","anambra","bauchi","bayelsa","benue","borno","cross river",
    "delta","ebonyi","edo","ekiti","enugu","gombe","imo","jigawa","kaduna","kano","katsina",
    "kebbi","kogi","kwara","lagos","nasarawa","niger","ogun","ondo","osun","oyo","plateau",
    "rivers","sokoto","taraba","yobe","zamfara","fct","abuja"
}

def _maybe_load_spacy():
    global _HAS_SPACY
    if not _HAS_SPACY:
        try:
            import spacy  # noqa: F401
            _HAS_SPACY = True
        except Exception:
            _HAS_SPACY = False
    return _HAS_SPACY

def _ensure_nltk_data():
    """Download the NLTK data used by preprocess_text if the build step didn't."""
    for resource, pkg in [("corpora/stopwords", "stopwords"),
                          ("tokenizers/punkt", "punkt"),
                          ("tokenizers/punkt_tab", "punkt_tab")]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk_data()

# Must match preprocess_text in notebooks/training.ipynb exactly: the saved
# vectorizer was fitted on text cleaned this way.
_KEEP_WORDS = {"i", "dont", "don't", "not", "no", "cases", "deaths", "outbreak", "fever", "virus", "health"}
_STOP_WORDS = set(stopwords.words("english")) - _KEEP_WORDS
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\S+")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
_SPACES_RE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Lowercase, strip URLs/mentions/non-ASCII, tokenize, drop punctuation and stopwords."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _URL_RE.sub(" ", t)
    t = _MENTION_RE.sub(" ", t)
    t = _NON_ASCII_RE.sub(" ", t)
    t = _SPACES_RE.sub(" ", t).strip()
    words = (w.translate(_PUNCT_TABLE) for w in word_tokenize(t))
    return " ".join(w for w in words if w.strip() and w not in _STOP_WORDS)

def naive_location_extract(text: str) -> Optional[str]:
    """Fallback extractor if spaCy isn't available. Looks for Nigerian states/cities keywords."""
    t = text.lower()
    # Simple noun-ish tokens split
    tokens = [w for w in re.findall(r"[a-z]+", t)]
    # Scan for multiword states first
    multi = ["akwa ibom", "cross river"]
    for phrase in multi:
        if phrase in t:
            return phrase.title()
    for tok in tokens:
        if tok in {"abuja"}:
            return tok.title()
        if tok in NIGERIA_STATES:
            return tok.title()
    return None

class InferenceService:
    """Loads vectorizer + classifier saved in the notebook and offers a simple predict() API.
    Expects two files next to this module (or cwd):
      - tfidf_vectorizer.joblib
      - final_model.joblib
    """
    def __init__(self, artifacts_dir: Optional[str] = None, enable_ner: bool = True):
        self.artifacts_dir = artifacts_dir or os.getenv("ARTIFACTS_DIR", ".")
        vec_path = os.path.join(self.artifacts_dir, "tfidf_vectorizer.joblib")
        clf_path = os.path.join(self.artifacts_dir, "final_model.joblib")
        if not os.path.exists(vec_path):
            raise FileNotFoundError(f"Missing vectorizer at {vec_path}")
        if not os.path.exists(clf_path):
            raise FileNotFoundError(f"Missing model at {clf_path}")
        self.vectorizer = joblib.load(vec_path)
        self.model = joblib.load(clf_path)
        self.enable_ner = enable_ner and _maybe_load_spacy()
        self._nlp = None
        if self.enable_ner:
            try:
                # Try loading a small English model; instruct users to install if missing
                import spacy
                self._nlp = spacy.load(os.getenv("SPACY_MODEL", "en_core_web_sm"))
            except Exception:
                self.enable_ner = False
                self._nlp = None

        # Try to get positive class index/prob support
        self._has_proba = hasattr(self.model, "predict_proba")

    def extract_location(self, raw_text: str) -> Optional[str]:
        if not raw_text or not isinstance(raw_text, str):
            return None
        if self.enable_ner and self._nlp is not None:
            doc = self._nlp(raw_text)
            # Prefer GPE (countries, cities) and LOC
            for ent in doc.ents:
                if ent.label_ in {"GPE", "LOC"} and len(ent.text) >= 2:
                    return ent.text.strip()
        # Fallback
        return naive_location_extract(raw_text)

    def predict(self, tweet_text: str) -> Dict[str, Any]:
        """Returns label + score + location (only if relevant)."""
        cleaned = preprocess_text(tweet_text)
        X = self.vectorizer.transform([cleaned])
        y = self.model.predict(X)[0]
        score = None
        if self._has_proba:
            try:
                proba = self.model.predict_proba(X)[0]
                # Attempt to map positive class (assume 1 or "relevant")
                if getattr(self.model, "classes_", None) is not None:
                    class_to_index = {c: i for i, c in enumerate(self.model.classes_)}
                    pos_idx = class_to_index.get(1, class_to_index.get("relevant", max(class_to_index.values())))
                    score = float(proba[pos_idx])
                else:
                    score = float(max(proba))
            except Exception:
                score = None

        is_relevant = bool(y == 1 or str(y).lower() in {"1", "relevant", "true", "yes"})
        loc = self.extract_location(tweet_text) if is_relevant else None
        return {
            "is_relevant": is_relevant,
            "label": y,
            "score": score,
            "location": loc,
            "cleaned_text": cleaned,
        }
