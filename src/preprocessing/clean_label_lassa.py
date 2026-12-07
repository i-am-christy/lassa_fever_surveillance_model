#!/usr/bin/env python3
"""
Clean and label the SocialData Lassa fever tweets for analysis and NER.

Input columns expected (as written by src/ingestion/social_data_scraping.py):
    tweet_id, created_at, text, lang, user_screen_name, user_location,
    user_followers, reply_count, retweet_count, like_count, quote_count,
    in_reply_to_id, is_quote, url, window

Usage (from anywhere; paths default to the repo's data/ folder):
    python src/preprocessing/clean_label_lassa.py
    python src/preprocessing/clean_label_lassa.py --langs en fr --annotation-sample 300
    python src/preprocessing/clean_label_lassa.py --drop-duplicates --sentiment
    python src/preprocessing/clean_label_lassa.py in.csv out.csv

Text columns in the output
    text_raw    original text, HTML entities decoded and unicode normalised
    text_ner    for NER models: keeps case and punctuation; drops URLs, emoji, the
                RT prefix and the leading reply @mentions; inline @handles keep
                their name without the @; hashtags are split into words
                (#OndoState -> Ondo State) so places and organisations are visible
    text_clean  for keyword rules and bag-of-words models: no mentions at all

What it does
    1. Cleaning: types, HTML entities, URLs, mentions, hashtags, emoji, whitespace,
       retweet prefixes, language filter, very short tweets. Duplicate texts are
       flagged (dup_count, dup_accounts); --drop-duplicates removes them.
    2. Labeling (rule based, transparent, easy to edit in the dictionaries below):
       source_type, topic flags + primary_topic, is_personal_voice, optional sentiment.
       These describe who posted and what about; they are not the relevance label
       used to train the classifier (see src/labeling/).
    3. Optional: a random sample file for manual annotation, so you can measure how
       accurate the rule based labels are before using them in analysis.
"""

import argparse
import html
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "raw" / "lassa_tweets_socialdata.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "tweets_clean_labeled.csv"

# ----------------------------------------------------------------------------
# Configuration: edit these to tune the labels
# ----------------------------------------------------------------------------

# Known accounts in this dataset (lowercase). Checked first, before the pattern fallbacks.
OFFICIAL_HEALTH_HANDLES = {
    "ncdcgov", "who", "whoafro", "cdcgov", "cdcglobal", "africacdc", "fmohnigeria",
    "nphcda", "ecowas_lic", "unicef", "unicefnigeria", "msf", "msf_nigeria",
    "wahoorg", "ecowas_ewarn", "osphcda", "nrcs_ng", "ooaswaho", "acegid_igh", "action_edo",
    "mohkebbistate", "mohgovgh", "mohs_sl", "oyosmoh01",
}
NEWS_MEDIA_HANDLES = {
    "mobilepunch", "punchnewspapers", "daily_trust", "premiumtimesng", "guardianngr",
    "guardiannigeria", "vanguardngrnews", "thenationnews", "leadershipnga",
    "channelstv", "thecableng", "saharareporters", "thisdaylive", "dailypostngr",
    "tribuneonlineng", "bbcnews", "reuters", "aljazeera", "cnn", "thesunnigeria", "allafrica",
    "pulsenigeria247", "businessdayng", "cgtnafrica", "daily_nigerian",
}
HEALTH_MEDIA_RESEARCH_HANDLES = {
    "nighealthwatch", "cepivaccines", "iavi", "who_research", "gavi", "nigeriahealthwatch",
    "flutrackers", "microbesinfect",
}

# Handle patterns, matched against the handle with its original case. Short acronyms
# (WHO, MOH) are also the start of common names (Whoever, Mohammed), so they only
# count in capitals or as a separate part of the handle.
OFFICIAL_RES = [
    re.compile(r"ncdc|fmoh|nphcda|phcda|africacdc|unicef|ministryofhealth", re.I),
    re.compile(r"^(cdc|msf)", re.I),        # every handle starting with these is the agency
    re.compile(r"^WHO"),                    # WHONigeria, WHO_Polio; not whoisfrance
    re.compile(r"M[Oo]H(?![a-z])"),         # MOHRiversState, KwaraMoH, LSMOH; not MohamedFall
]
NEWS_RE = re.compile(
    r"news|punch|vanguard|guardian|tribune|herald|channels|premiumtimes|leadership|"
    r"thisday|dailypost|dailytrust|daily_trust|thecable|saharareporters|reporters|"
    r"tvc|ngr$|_tv$|radio|fm$|gazette|bulletin", re.I)
RESEARCH_RES = [
    re.compile(r"journal|research|science|institute|univ|virolog|vaccine|genom|health(watch)?$", re.I),
    # "lab" only as its own word: jbloom_lab, SeedingLabs, LabMedica; not Folabi, Olabisi
    re.compile(r"labs?$|_labs?(?![a-z])|Labs?(?![a-z])"),
]

# Topic dictionaries. Each topic is a regex; a tweet can match several topics.
# Words that appear in most tweets regardless of topic (rats, support, records) are
# only counted in a phrase that carries the topic.
TOPIC_PATTERNS = {
    "outbreak_status": r"\b(confirmed|suspected|new|total|cumulative)\s+cases?\b|\bcases?\b|\bdeaths?\b|\bd(ie|ies|ied)\b|\bdead\b|"
                       r"\bfatalit\w*|\bcfr\b|case fatality|\bkill(s|ed)\b|death toll|\bsurge\b|\bspike\b|"
                       r"\boutbreak\b|\brecord(s|ed)? \d+|\bclaim(s|ed)? (\d+ |the |\w+ )?lives?\b|"
                       r"\binfect(?:ed|ions?)\b|sit(uation)? ?rep(ort)?|\bsitrep\b|\bepidemiological\b|\bweek \d+\b",
    "prevention_hygiene": r"\bprevent\w*|\bhygiene\b|\btransmi(t|ts|tted|ssion)\b|\bexcreta\b|\bwash\w*|\bhand ?washing\b|\bmastomys\b|"
                          r"\b(rodent|rat)[- ]?(control|proof\w*|traps?|poison|infestation|droppings|urine)\b|"
                          r"\b(keep|kill|get rid of|eliminate|chase|trap)\b(\s+\w+){0,3}\s+(rats?|rodents?|mice)\b|"
                          r"\bstore food\b|\bcover(ed)? food\b|\bsanitation\b|\bsanitiz\w*|\bfumigat\w*|\bgarri\b|"
                          r"\bprotect (yourself|your)\b|\bkeep (your )?(home|environment|house)\b|"
                          r"\bavoid (contact|eating|bush ?meat|rats?|rodents?)\b",
    "symptoms_treatment": r"\bsymptoms?\b|\bbleeding\b|\bheadache\b|\bsore throat\b|\bvomit\w*|\bdiagnos\w*|\btest(ed|ing|s)?\b|"
                          r"\bribavirin\b|\bisolation\b|\bpcr\b|\btreat(ed|ment|able)?\b|\bhospital\b|\bclinic\b|\bpatients?\b|\bsurvivors?\b|"
                          r"\bsee a doctor\b|\bseek (medical|care)\b|\bearly (detection|treatment|diagnosis)\b",
    "research_vaccine": r"\bvaccin\w*|\btrials?\b|\bcepi\b|\bgenom\w*|\bsequenc\w*|\bstudy\b|\bstudies\b|\bresearch\w*|"
                        r"\bjournal\b|\bantibod\w*|\bphase (1|2|3|i|ii|iii)\b|\bdiagnostics?\b|\biavi\b|\bpublished\b|"
                        r"\bscientists?\b|\bpaper\b|\bmodell?ing\b|\bpathogen\b|\bpreprint\b|\bassays?\b|\bphylogen\w*|\bglycan\w*",
    "response_policy": r"\bgovernment\b|\bminister\b|\bministry\b|\bgovernor\b|\bcommissioner\b|\bfunding\b|\bfunds?\b|"
                       r"\bemergency\b|\beoc\b|\bresponse\b|\bpreparedness\b|\bhealth ?workers?\b|\bsurveillance\b|"
                       r"\bdeclare[sd]?\b|\bipc\b|\bdonat\w*|\bpolicy\b|\bbudget\b|\bstrike\b|\bnurses?\b|\bdoctors?\b|"
                       r"\bcontact tracing\b|\bdeploy\w*|\b(increase[sd]?|provide[sd]?|scale[sd]? up) support\b|"
                       r"\bsupport(s|ed|ing)? (the )?(response|states?|government|health ?workers?|efforts?|affected)\b",
    "awareness_campaign": r"\bawareness\b|\bsensiti[sz]\w*|\bcampaign\b|\benlighten\w*|\beducat\w*|\bwebinar\b|\bconference\b|"
                          r"\bjoin us\b|\bsave the date\b|\bsymposium\b|\bworkshop\b|\bsummit\b|\blive on\b|\btune in\b|"
                          r"\bfact ?check\b|\bmyths?\b|\bmisinformation\b|\bfake news\b|\brumou?rs?\b",
}
TOPIC_RES = {k: re.compile(v, re.I) for k, v in TOPIC_PATTERNS.items()}
# Nearly every tweet mentions cases or deaths, so outbreak_status loses ties to the
# more specific topics.
PRIMARY_TIE_ORDER = ["symptoms_treatment", "research_vaccine", "prevention_hygiene",
                     "awareness_campaign", "response_policy", "outbreak_status"]

ORG_MIN_TWEETS, ORG_MIN_URL_SHARE, ORG_MAX_FIRST_PERSON = 30, 0.85, 0.05

# First person words. A bare "I" counts unless it is a numeral (phase I, type I).
FIRST_PERSON_RE = re.compile(r"\b(?:i'm|i’m|i've|i’ve|i'd|i’d|i'll|i’ll|my|me|myself|mine)\b", re.I)
PRONOUN_I_RE = re.compile(r"(?<![Pp]hase )(?<![Tt]ype )(?<![Ss]tage )(?<![Cc]lass )(?<![Gg]rade )"
                          r"(?<![Pp]art )(?<![Ll]evel )(?<![Ww]ar )\b[Ii]\b(?!\.\w)")

# Tiny English stopword list, only used to guess language for rows where lang is missing.
EN_STOPWORDS = {
    "the", "and", "of", "to", "in", "is", "for", "on", "with", "that", "are", "as", "at",
    "by", "from", "this", "be", "it", "an", "has", "have", "was", "will", "not", "we",
}

# ----------------------------------------------------------------------------
# Regexes for cleaning
# ----------------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
MENTION_RE = re.compile(r"(?<!\w)@(\w{1,30})")
HASHTAG_RE = re.compile(r"(?<!\w)#(\w+)")
RT_PREFIX_RE = re.compile(r"^\s*RT @\w+:\s*", re.I)
LEADING_MENTIONS_RE = re.compile(r"^(\s*@\w{1,30})+\s*")  # reply-chain addressees
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"  # symbols, pictographs, emoticons, transport, supplemental
    "\U00002600-\U000027BF"  # misc symbols, dingbats
    "\U0001F000-\U0001F2FF"  # mahjong, cards, enclosed
    "\U0001F1E6-\U0001F1FF"  # flags
    "\U00002B00-\U00002BFF"  # arrows, stars
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero width joiner
    "\U000020E3"             # keycap
    "]+",
    flags=re.UNICODE,
)
MULTISPACE_RE = re.compile(r"\s+")
TRAILING_ELLIPSIS_RE = re.compile(r"(…|\.\.\.)\s*$")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")


# ----------------------------------------------------------------------------
# Cleaning helpers
# ----------------------------------------------------------------------------
def normalize_text(raw: str) -> str:
    """Unescape HTML entities, normalise unicode, strip control characters."""
    s = html.unescape(str(raw))
    s = html.unescape(s)  # some rows are double escaped (&amp;amp;)
    s = unicodedata.normalize("NFKC", s)
    s = "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    return s


def split_hashtag(tag: str) -> str:
    """#OndoState -> Ondo State, #NCDCUpdate -> NCDC Update, #Lassa_Fever -> Lassa Fever."""
    return CAMEL_SPLIT_RE.sub(" ", tag.replace("_", " "))


def clean_text(s: str) -> str:
    """Keyword/bag-of-words text: no RT prefix, URLs, mentions, emoji; hashtags become plain words."""
    s = RT_PREFIX_RE.sub("", s)
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(r"\1", s)
    s = EMOJI_RE.sub(" ", s)
    s = TRAILING_ELLIPSIS_RE.sub("", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def ner_text(s: str) -> str:
    """NER text: keeps case, punctuation and the names inside @handles and hashtags."""
    s = RT_PREFIX_RE.sub("", s)
    s = URL_RE.sub(" ", s)
    s = LEADING_MENTIONS_RE.sub("", s)          # "@a @b reply text" -> "reply text"
    s = MENTION_RE.sub(r"\1", s)                # "via @NCDCgov" -> "via NCDCgov"
    s = HASHTAG_RE.sub(lambda m: split_hashtag(m.group(1)), s)
    s = EMOJI_RE.sub(" ", s)
    s = TRAILING_ELLIPSIS_RE.sub("", s)
    return MULTISPACE_RE.sub(" ", s).strip()


def dedup_key(s: str) -> str:
    """Lowercase letters/digits only, so tiny formatting differences still match."""
    return re.sub(r"[\W_]+", "", s.lower())


def guess_english(s: str) -> bool:
    """Used only where the lang field is missing."""
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 10:
        return False
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    words = re.findall(r"[a-z']+", s.lower())
    hits = sum(w in EN_STOPWORDS for w in words)
    return ascii_ratio > 0.9 and hits >= 2


def has_first_person(s: str) -> bool:
    return bool(FIRST_PERSON_RE.search(s) or PRONOUN_I_RE.search(s))


# ----------------------------------------------------------------------------
# Labeling helpers
# ----------------------------------------------------------------------------
def label_source(handle, raw_text: str) -> tuple[str, str]:
    """Return (source_type, method). Falls back to 'unknown' when there is no author."""
    if pd.isna(handle) or not str(handle).strip():
        # Rows collected without author metadata. Use weak text clues only.
        t = raw_text.lower()
        if "ncdc" in t and ("situation report" in t or "sitrep" in t):
            return "official_health", "text_clue"
        return "unknown", "no_author"
    h = str(handle).strip()
    hl = h.lower()
    if hl in OFFICIAL_HEALTH_HANDLES:
        return "official_health", "handle_list"
    if hl in NEWS_MEDIA_HANDLES:
        return "news_media", "handle_list"
    if hl in HEALTH_MEDIA_RESEARCH_HANDLES:
        return "health_research_org", "handle_list"
    if any(rx.search(h) for rx in OFFICIAL_RES):
        return "official_health", "handle_pattern"
    if NEWS_RE.search(h):
        return "news_media", "handle_pattern"
    if any(rx.search(h) for rx in RESEARCH_RES):
        return "health_research_org", "handle_pattern"
    return "individual_or_other", "default"


def label_topics(text: str) -> dict:
    return {f"topic_{k}": bool(rx.search(text)) for k, rx in TOPIC_RES.items()}


def pick_primary_topic(text: str) -> str:
    """Topic with the most distinct matched terms; ties follow PRIMARY_TIE_ORDER."""
    best, best_n = "other", 0
    for k in PRIMARY_TIE_ORDER:
        n = len({m.group(0).lower() for m in TOPIC_RES[k].finditer(text)})
        if n > best_n:
            best, best_n = k, n
    return best


def add_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        print("  [skip] sentiment: install with `pip install vaderSentiment`", file=sys.stderr)
        return df
    sia = SentimentIntensityAnalyzer()
    # VADER is English only and uses case and punctuation, so score the text that keeps them.
    scores = df["text_clean"].map(lambda t: sia.polarity_scores(t)["compound"])
    df["sentiment_score"] = scores
    df["sentiment_label"] = pd.cut(
        scores, bins=[-1.01, -0.05, 0.05, 1.01], labels=["negative", "neutral", "positive"]
    ).astype(str)
    return df


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default=str(DEFAULT_INPUT),
                    help=f"default: {DEFAULT_INPUT.relative_to(ROOT)}")
    ap.add_argument("output", nargs="?", default=str(DEFAULT_OUTPUT),
                    help=f"default: {DEFAULT_OUTPUT.relative_to(ROOT)}")
    ap.add_argument("--langs", nargs="+", default=["en"],
                    help="Language codes to keep (default: en). Use 'all' to keep everything.")
    ap.add_argument("--min-words", type=int, default=3, help="Drop tweets shorter than this after cleaning.")
    ap.add_argument("--drop-missing-metadata", action="store_true",
                    help="Drop the rows that have no author/engagement data (default: keep and flag).")
    ap.add_argument("--drop-duplicates", action="store_true",
                    help="Keep only the earliest copy of each duplicate text (default: keep all and flag). "
                         "The same headline posted by many accounts is a volume signal, so only drop "
                         "duplicates for tasks like model training.")
    ap.add_argument("--sentiment", action="store_true", help="Add VADER sentiment (English only).")
    ap.add_argument("--annotation-sample", type=int, default=0,
                    help="Also write N random rows to <output>_annotation_sample.csv for manual labeling.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_path = Path(args.output)

    def step(name, df):
        print(f"  {name:<46}{len(df):>8,}")

    print("Cleaning")
    # IDs are 18-19 digits; read them as text so they don't lose their last digits.
    df = pd.read_csv(args.input, dtype={"tweet_id": str, "in_reply_to_id": str}, low_memory=False)
    step("loaded", df)

    # --- types ---------------------------------------------------------------
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    for c in ["user_followers", "reply_count", "retweet_count", "like_count", "quote_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["in_reply_to_id"] = df["in_reply_to_id"].str.replace(r"\.0$", "", regex=True)
    df["is_reply"] = df["in_reply_to_id"].notna()
    df["is_quote"] = df["is_quote"].map({True: True, False: False, "True": True, "False": False})

    before = len(df)
    df = df.dropna(subset=["tweet_id", "created_at", "text"])
    df = df.drop_duplicates(subset="tweet_id")
    if len(df) != before:
        step("dropped bad id/date/text, duplicate ids", df)

    # --- missing metadata rows ----------------------------------------------
    df["has_metadata"] = df["user_screen_name"].notna()
    if args.drop_missing_metadata:
        df = df[df["has_metadata"]]
        step("dropped rows with no metadata", df)

    # --- text ----------------------------------------------------------------
    df["text_raw"] = df["text"].map(normalize_text)
    df["is_retweet"] = df["text_raw"].str.match(RT_PREFIX_RE)
    df["urls"] = df["text_raw"].map(lambda s: " ".join(URL_RE.findall(s)))
    df["mentions"] = df["text_raw"].map(lambda s: " ".join(m.lower() for m in MENTION_RE.findall(s)))
    df["hashtags"] = df["text_raw"].map(lambda s: " ".join(h.lower() for h in HASHTAG_RE.findall(s)))
    df["has_url"] = df["urls"].ne("")
    df["text_clean"] = df["text_raw"].map(clean_text)
    df["text_ner"] = df["text_raw"].map(ner_text)
    df["word_count"] = df["text_clean"].str.split().str.len()

    # --- language ------------------------------------------------------------
    df["lang"] = df["lang"].fillna("und")
    df["lang_guessed"] = False
    missing = df["lang"].eq("und")
    guess = df.loc[missing, "text_clean"].map(guess_english)
    df.loc[guess[guess].index, "lang"] = "en"
    df.loc[guess[guess].index, "lang_guessed"] = True
    if "all" not in args.langs:
        df = df[df["lang"].isin(args.langs)]
        step(f"kept languages {args.langs}", df)

    # --- short and duplicate tweets -----------------------------------------
    df = df[df["word_count"] >= args.min_words]
    step(f"dropped < {args.min_words} words after cleaning", df)

    df = df.sort_values("created_at").copy()
    key = df["text_clean"].map(dedup_key)
    df["dup_count"] = key.map(key.value_counts())
    df["dup_accounts"] = df.groupby(key)["user_screen_name"].transform("nunique")
    df["is_duplicate_text"] = key.duplicated(keep="first")  # True for every copy after the earliest
    if args.drop_duplicates:
        df = df[~df["is_duplicate_text"]]
        step("dropped duplicate texts (kept earliest)", df)
    else:
        print(f"  {'duplicate texts flagged (not dropped)':<46}{int(df['is_duplicate_text'].sum()):>8,}")

    # --- time and engagement features ---------------------------------------
    df["year"] = df["created_at"].dt.year
    df["month"] = df["created_at"].dt.strftime("%Y-%m")
    df["engagement"] = df[["reply_count", "retweet_count", "like_count", "quote_count"]].sum(axis=1, min_count=1)

    # --- labels --------------------------------------------------------------
    print("Labeling")
    src = [label_source(h, t) for h, t in zip(df["user_screen_name"], df["text_raw"])]
    df["source_type"] = [s[0] for s in src]
    df["source_type_method"] = [s[1] for s in src]

    # Fallback for unlisted accounts: prolific accounts that nearly always post links and
    # almost never write in the first person behave like organisations or aggregators.
    fp = df["text_clean"].map(has_first_person)
    stats = pd.DataFrame({"url": df["has_url"], "fp": fp}).groupby(df["user_screen_name"]).agg(
        n=("url", "size"), url=("url", "mean"), fp=("fp", "mean"))
    org_like = set(stats[(stats.n >= ORG_MIN_TWEETS) & (stats.url >= ORG_MIN_URL_SHARE)
                         & (stats.fp <= ORG_MAX_FIRST_PERSON)].index)
    mask = df["source_type"].eq("individual_or_other") & df["user_screen_name"].isin(org_like)
    df.loc[mask, "source_type"] = "organization_other"
    df.loc[mask, "source_type_method"] = "behaviour"

    topics = pd.DataFrame([label_topics(t) for t in df["text_clean"]], index=df.index)
    df = pd.concat([df, topics], axis=1)
    df["primary_topic"] = [pick_primary_topic(t) for t in df["text_clean"]]
    df["n_topics"] = topics.sum(axis=1)
    df["needs_review"] = df["primary_topic"].eq("other") | df["source_type"].eq("unknown")
    df["is_personal_voice"] = df["source_type"].eq("individual_or_other") & fp

    if args.sentiment:
        df = add_sentiment(df)

    # --- column order and save ----------------------------------------------
    front = ["tweet_id", "created_at", "year", "month", "window", "lang", "lang_guessed",
             "user_screen_name", "user_location", "user_followers", "source_type", "source_type_method",
             "text_raw", "text_ner", "text_clean", "word_count", "hashtags", "mentions", "urls", "has_url",
             "is_retweet", "is_reply", "is_quote", "is_duplicate_text", "dup_count", "dup_accounts",
             "has_metadata", "primary_topic", "n_topics", *topics.columns, "is_personal_voice",
             "reply_count", "retweet_count", "like_count", "quote_count", "engagement",
             "needs_review", "in_reply_to_id", "url", "sentiment_score", "sentiment_label"]
    df = df[[c for c in front if c in df.columns]].sort_values("created_at").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # --- report --------------------------------------------------------------
    print(f"\nSaved {len(df):,} rows x {df.shape[1]} columns to {out_path}\n")
    print("source_type:\n" + df["source_type"].value_counts().to_string() + "\n")
    print("primary_topic:\n" + df["primary_topic"].value_counts().to_string() + "\n")
    print(f"needs_review: {df['needs_review'].sum():,} rows ({df['needs_review'].mean():.1%})")

    if args.annotation_sample > 0:
        n = min(args.annotation_sample, len(df))
        sample = df.sample(n, random_state=args.seed)[
            ["tweet_id", "user_screen_name", "text_clean", "source_type", "primary_topic"]
        ].copy()
        sample["human_source_type"] = ""
        sample["human_primary_topic"] = ""
        path = out_path.with_name(out_path.stem + "_annotation_sample.csv")
        sample.to_csv(path, index=False)
        print(f"Annotation sample ({n}) saved to {path}")


if __name__ == "__main__":
    main()
