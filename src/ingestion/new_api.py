import json
import os
import time
import datetime as dt
from pathlib import Path

import requests
from dotenv import load_dotenv

API = "https://newsapi.org/v2/everything"

# This file lives in src/ingestion/, so the project root is two levels up.
ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
OUT = ROOT / "data" / "raw" / "newsapi_articles.jsonl"

# Reads .env into environment variables. Real environment variables still win.
load_dotenv(ENV_FILE)

KEY = os.environ.get("NEWSAPI_KEY")
if not KEY:
    raise SystemExit(f"NEWSAPI_KEY not found. Add it to {ENV_FILE}")

QUERIES = ['"lassa fever"', '"lassa virus"']
# The free plan only reaches back about one month, so start 28 days ago.
FROM = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=28)).strftime("%Y-%m-%d")
PAGE_SIZE = 100
MAX_PAGES = 3          # free plan limits total results per query; a short page means "done"
SLEEP_SECONDS = 2
MAX_RETRIES = 3


def fetch_page(q, page):
    params = {
        "q": q,
        "language": "en",
        "from": FROM,
        "sortBy": "publishedAt",
        "pageSize": PAGE_SIZE,
        "page": page,
    }
    headers = {"X-Api-Key": KEY}
    for attempt in range(1, MAX_RETRIES + 1):
        r = requests.get(API, params=params, headers=headers, timeout=30)
        try:
            data = r.json()
        except ValueError:
            data = {}
        if r.status_code == 429 or data.get("code") == "rateLimited":
            wait = 60 * attempt
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 200 and data.get("status") == "ok":
            return data
        # Other errors (bad key, plan limits) won't fix themselves, so stop.
        raise SystemExit(f"NewsAPI error {r.status_code}: {data.get('code')} {data.get('message')}")
    raise SystemExit("Still rate limited after retries. Try again later.")


def load_seen():
    seen = set()
    if OUT.exists():
        with OUT.open(encoding="utf-8") as f:
            for line in f:
                seen.add(json.loads(line)["url"])
    return seen


def main():
    seen = load_seen()
    print(f"Already have {len(seen)} URLs. Searching from {FROM}.")
    total_new = 0

    with OUT.open("a", encoding="utf-8") as out:
        for q in QUERIES:
            for page in range(1, MAX_PAGES + 1):
                data = fetch_page(q, page)
                articles = data.get("articles", [])
                new = 0
                for a in articles:
                    url = a.get("url")
                    if not url or url in seen or a.get("title") == "[Removed]":
                        continue
                    seen.add(url)
                    a["query"] = q
                    out.write(json.dumps(a, ensure_ascii=False) + "\n")
                    new += 1
                out.flush()
                total_new += new
                print(f"{q} page {page}: {len(articles)} returned, {new} new")
                if len(articles) < PAGE_SIZE:
                    break
                time.sleep(SLEEP_SECONDS)

    print(f"Done. {total_new} new articles added to {OUT.name}.")


if __name__ == "__main__":
    main()