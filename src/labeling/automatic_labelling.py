"""Rule-based weak labeling of tweets as relevant (1) or irrelevant (0) to Lassa fever.

Expects the columns id, text, lang and userLocation, and writes the input with an
added auto_label column.

Usage:
    python src/labeling/automatic_labelling.py
    python src/labeling/automatic_labelling.py --input path/to/tweets.csv --output path/to/out.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "labeled" / "tweets_labeled.csv"
DEFAULT_OUTPUT = ROOT / "data" / "labeled" / "tweets_auto_labeled.csv"

# Define strongly relevant keywords and phrases for relevance.
# These are case-insensitive. Prioritize specific and unambiguous terms.
relevant_keywords = [
    r'rapid\s+response', # Related to emergency response
    r'emergency\s+preparedness', # Related to public health response
    r'confirmed\s+cases',
    r'suspected\s+cases',
    r'new\s+cases',
    r'total\s+cases',
    r'outbreak\s+in\s+(?:edo|ondo|ebonyi|nasarawa|kaduna|bauchi|plateau|taraba|delta|rivers)', # Specific states often affected by Lassa fever
    r'(?:deaths?|fatalit(?:y|ies))\s+from?\s+lassa', # e.g., "deaths from lassa", "fatality lassa"
    r'\d+\s+(?:cases?|deaths?|fatalit(?:y|ies))\s+of\s+lassa', # e.g., "155 deaths of lassa"
    r'lassa\s+fever\s+spread',
    r'lassa\s+fever\s+prevention',
    r'lassa\s+fever\s+surveillance',
    r'hospital(?:ized)?\s+lassa',
    r'lassa\s+testing',
    r'lassa\s+vaccine\s+development',
    r'ribavirin', # Antiviral drug for Lassa fever
    r'community\s+engagement\s+lassa'
]

# States/locations relevant to Lassa Fever (can be used independently or in proximity)
nigerian_lassa_states = [
    r'edo', r'ondo', r'ebonyi', r'nasarawa', r'kaduna', r'bauchi',
    r'plateau', r'taraba', r'delta', r'rivers', r'benue', r'kogi',
    r'cross\s+river', r'ogun', r'lagos', r'kano', r'nigeria' # Include Nigeria as a strong location
]

# Compile relevant regex patterns for faster matching
# Using a set to avoid duplicate patterns if a keyword appears in multiple lists
all_relevant_patterns_str = relevant_keywords + nigerian_lassa_states
relevant_pattern = re.compile('|'.join(set(all_relevant_patterns_str)), re.IGNORECASE)

# Define patterns that strongly indicate irrelevance despite containing "Lassa"
# These should be very specific to avoid false negatives.
irrelevant_lassa_phrases = [
    r'lassa\s+sta', # Italian phrase "leave it"
    r'ma\s+lassa', # Italian "but leave"
    r'lassa(?:[a-z]+)?\b(?![a-z]*\s*(?:fever|virus|case|outbreak|patient|diagnosis|treatment|vaccine))', # "Lassa" not followed by a core medical term
]
irrelevant_lassa_pattern = re.compile('|'.join(irrelevant_lassa_phrases), re.IGNORECASE)

# --- Labeling Function ---
def label_tweet(row): 
    text = str(row['text']) # Ensure text is string, handle potential NaN
    lang = str(row['lang']) # Ensure lang is string
    user_location = str(row['userLocation']).lower() if pd.notna(row['userLocation']) else ''

    # Rule 1: Prioritize non-English tweets as irrelevant (if your project is English-focused)
    # This rule is placed first to quickly filter out irrelevant languages.
    if lang != 'en':
        return 0

    # Rule 2: Check for strongly relevant keywords/phrases
    # If any strong relevant pattern is found, mark as relevant.
    if relevant_pattern.search(text):
        return 1
    
    # Rule 3: Heuristic for ambiguous "Lassa" without strong context (Potential refinement)
    # If "Lassa" is present, but none of the strongly relevant patterns are found,
    # and it matches an irrelevant pattern, then classify as irrelevant.
    if 'lassa' in text.lower() and irrelevant_lassa_pattern.search(text):
         return 0

    # Rule 4: Geolocation-based relevance (If you have reliable userLocation data)
    # If 'lassa' is mentioned AND the user's location is a known endemic state,
    # and it hasn't been caught by other rules, might be relevant.
    # This is a weaker signal, use with caution if locations are unreliable.
    if 'lassa' in text.lower() and any(state_keyword in user_location for state_keyword in nigerian_lassa_states):
        return 1

    # Rule 5: Default to irrelevant if no specific relevant patterns found.
    return 0

# --- Main Script ---
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype={"id": str})
    print(f"Loaded {len(df)} tweets from {args.input}")

    df["auto_label"] = df.apply(label_tweet, axis=1)

    print("\nAuto-label distribution:")
    print(df["auto_label"].value_counts())
    if "label" in df:
        agree = (df["auto_label"] == df["label"]).mean()
        print(f"\nAgreement with existing manual labels: {agree:.1%}")
    print("\nExamples of relevant (1) tweets:")
    print(df[df["auto_label"] == 1][["id", "text", "lang", "userLocation"]].head(5))
    print("\nExamples of irrelevant (0) tweets:")
    print(df[df["auto_label"] == 0][["id", "text", "lang", "userLocation"]].head(5))

    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
