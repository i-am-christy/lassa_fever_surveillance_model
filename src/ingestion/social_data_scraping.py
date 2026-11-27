import os
import csv
import time
import requests
from pathlib import Path
from dotenv import load_dotenv

from urllib.parse import urlencode

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
API_KEY = os.getenv("SOCIALDATA_API_KEY")

BASE_URL = "https://api.socialdata.tools/twitter/search"

# Replace these with your actual research dates.
START_DATE = "2024-01-01"
END_DATE = "2026-12-31"

MAX_TWEETS = 30000
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_FILE = ROOT / "data" / "raw" / "lassa_fever_tweets_social_data.csv"

SEARCH_QUERIES = [
    '"Lassa fever" (outbreak OR cases OR suspected OR confirmed OR deaths OR NCDC)',

    '("Lassa fever" OR "Lassa virus") '
    '(transmission OR infected OR hospitalised OR hospitalized '
    'OR treatment OR isolation OR "contact tracing")',

    '("Lassa fever" OR "Lassa virus") '
    '(symptoms OR bleeding OR haemorrhage OR hemorrhage '
    'OR ribavirin OR "rat exposure")',

    '"zazzabin Lassa"',
    '"iba Lassa"',
]

if not API_KEY:
    raise ValueError("Set SOCIALDATA_API_KEY first.")

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Accept": "application/json"
}

seen_ids = set()
total_saved = 0

# Create the CSV with headers.
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "tweet_id",
            "text",
            "created_at",
            "search_query"
        ]
    )
    writer.writeheader()


def collect_query(base_query):

    global total_saved

    date_query = (
        f"since:{START_DATE} "
        f"until:{END_DATE}"
    )

    query = f"{base_query} {date_query}"

    cursor = None
    page_count = 0

    while total_saved < MAX_TWEETS:

        params = {
            "query": query,
            "type": "Latest"
        }

        if cursor:
            params["cursor"] = cursor

        response = requests.get(
            BASE_URL,
            headers=headers,
            params=params,
            timeout=60
        )

        if response.status_code != 200:
            print("API error:", response.status_code)
            print(response.text)
            break

        data = response.json()

        tweets = data.get("tweets", [])

        if not tweets:
            print("No more tweets for:", base_query)
            break

        new_rows = []

        for tweet in tweets:

            tweet_id = tweet.get("id_str")

            if not tweet_id or tweet_id in seen_ids:
                continue

            text = (
                tweet.get("full_text")
                or tweet.get("text")
                or ""
            )

            created_at = tweet.get("tweet_created_at")

            if not text.strip() or not created_at:
                continue

            seen_ids.add(tweet_id)

            new_rows.append({
                "tweet_id": tweet_id,
                "text": text,
                "created_at": created_at,
                "search_query": base_query
            })

        with open(
            OUTPUT_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "tweet_id",
                    "text",
                    "created_at",
                    "search_query"
                ]
            )

            writer.writerows(new_rows)

        total_saved += len(new_rows)
        page_count += 1

        print(
            f"Query: {base_query[:45]} | "
            f"Page: {page_count} | "
            f"New tweets: {len(new_rows)} | "
            f"Total: {total_saved}"
        )

        cursor = data.get("next_cursor")

        if not cursor:
            break

        # Be considerate of API request limits.
        time.sleep(1.5)


for search_query in SEARCH_QUERIES:

    if total_saved >= MAX_TWEETS:
        break

    collect_query(search_query)

print(f"Collection complete: {total_saved} tweets")
