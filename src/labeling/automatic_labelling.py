import pandas as pd
import re

# --- Configuration ---
input_csv_file = 'tweets_for_labeling.csv'
output_csv_file = 'tweets_automatically_labeled.csv'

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
    r'lassa(?:[a-z]+)?\b(?![a-z]*\s*(?:fever|virus|case|outbreak|patient|diagnosis|treatment|vaccine))', # "Lassa" not followed by a core medical term]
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
if __name__ == "__main__":
    try:
        # Load the dataset
        df = pd.read_csv(input_csv_file)
        print(f"Loaded {len(df)} tweets from {input_csv_file}")

        # Apply the labeling function to create the 'label' column
        df['label'] = df.apply(label_tweet, axis=1)

        # Display some statistics
        print("\nLabel distribution:")
        print(df['label'].value_counts())
        print("\nExamples of Relevant (Label 1) tweets:")
        # Displaying more columns for better context
        print(df[df['label'] == 1][['id', 'text', 'lang', 'userLocation']].head(5))
        print("\nExamples of Irrelevant (Label 0) tweets:")
        # Displaying more columns for better context
        print(df[df['label'] == 0][['id', 'text', 'lang', 'userLocation']].head(5))

        # Save the labeled DataFrame to a new CSV file
        df.to_csv(output_csv_file, index=False, encoding='utf-8')
        print(f"\nAutomatically labeled data saved to {output_csv_file}")

    except FileNotFoundError:
        print(f"Error: The file '{input_csv_file}' was not found.")
        print("Please ensure the CSV file is in the same directory as the script or provide the full path.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
