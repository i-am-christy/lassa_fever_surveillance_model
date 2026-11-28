"""Collect Lassa fever tweets from the SocialData API on a fixed dollar budget.

The date range is split into monthly windows. Each window gets an equal share
of the remaining budget, so quiet months hand their unused share to later ones.
Progress and spend are saved after every page, so the script can be stopped and
re-run without paying twice for the same window.

Usage (from anywhere):
    python src/ingestion/social_data_scraping.py --budget 9.50
    python src/ingestion/social_data_scraping.py --budget 0.05 --start 2025-01-01 --end 2025-02-01   # test run
"""
import argparse
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

API_URL = "https://api.socialdata.tools/twitter/search"
PRICE_PER_TWEET = 0.0002  # USD; SocialData bills every tweet returned, duplicates included

# One query instead of several overlapping ones, because overlap is billed.
# Bare "lassa" is too noisy (an ordinary word in Hungarian/Italian, a surname, a town),
# so it must appear with a disease-related word. #LassaFever is a single token and needs
# its own term. Retweets add no new text.
QUERY = (
    '(lassafever OR "zazzabin lassa" OR "iba lassa" OR '
    "(lassa (fever OR virus OR ncdc OR outbreak OR rat OR rats OR rodent OR rodents "
    "OR cases OR deaths OR suspected OR confirmed OR ribavirin))) -filter:retweets"
)

OUT = ROOT / "data" / "raw" / "lassa_tweets_socialdata.csv"
STATE = ROOT / "data" / "raw" / "lassa_tweets_socialdata_state.json"
# Tweets already collected elsewhere. Their IDs are skipped when saving.
KNOWN = [
    (ROOT / "data" / "raw" / "lassa_fever_tweets_social_data.csv", "tweet_id"),
    (ROOT / "data" / "labeled" / "tweets_for_labeling.csv", "id"),
]

FIELDS = [
    "tweet_id", "created_at", "text", "lang",
    "user_screen_name", "user_location", "user_followers",
    "reply_count", "retweet_count", "like_count", "quote_count",
    "in_reply_to_id", "is_quote", "url", "window",
]

SLEEP_SECONDS = 0.6  # API limit is 120 requests/minute
MAX_RETRIES = 4       # for API errors (429/5xx)
NETWORK_RETRIES = 13  # for connection/DNS failures: 15s, 30s, 45s, then 60s each, about 10 minutes


class OutOfCredit(Exception):
    pass


def month_windows(start, end):
    windows = []
    cur = start
    while cur < end:
        nxt = (cur.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        windows.append((cur, min(nxt, end)))
        cur = nxt
    return windows


def load_state():
    if STATE.exists():
        state = json.loads(STATE.read_text())
        if state.get("query") != QUERY:
            raise SystemExit(f"{STATE.name} was made with a different QUERY. Resuming would mix results; "
                             "rename or delete it (and the output CSV) to start fresh.")
        return state
    return {"query": QUERY, "billed_tweets": 0, "windows": {}}


def save_state(state):
    STATE.write_text(json.dumps(state, indent=1))


def load_known_ids():
    ids = set()
    for path, col in KNOWN + [(OUT, "tweet_id")]:
        if path.exists():
            with path.open(encoding="utf-8", newline="") as f:
                ids.update(row[col] for row in csv.DictReader(f) if row.get(col))
    return ids


def fetch(session, query, cursor):
    params = {"query": query, "type": "Latest"}
    if cursor:
        params["cursor"] = cursor
    attempt = 0
    network_failures = 0
    while attempt < MAX_RETRIES:
        time.sleep(SLEEP_SECONDS)
        try:
            r = session.get(API_URL, params=params, timeout=60)
        except requests.RequestException as e:
            # Connection drops can last minutes; wait them out (about 10 minutes in total)
            # before stopping. These don't count against MAX_RETRIES for API errors.
            network_failures += 1
            if network_failures > NETWORK_RETRIES:
                break
            wait = min(15 * network_failures, 60)
            print(f"    network error ({type(e).__name__}), retry {network_failures}/{NETWORK_RETRIES} in {wait}s")
            time.sleep(wait)
            continue
        attempt += 1
        if r.status_code == 200:
            return r.json()
        if r.status_code == 402:
            raise OutOfCredit(r.text)
        if r.status_code in (429, 500, 502, 503, 504):
            print(f"    HTTP {r.status_code}, retrying in {15 * attempt}s")
            time.sleep(15 * attempt)
            continue
        raise SystemExit(f"API error {r.status_code}: {r.text[:300]}")
    raise SystemExit("Too many failed retries; stopping. Re-run to resume.")


def to_row(t, window_key):
    user = t.get("user") or {}
    screen = user.get("screen_name") or ""
    return {
        "tweet_id": t.get("id_str"),
        "created_at": t.get("tweet_created_at"),
        "text": t.get("full_text") or t.get("text") or "",
        "lang": t.get("lang"),
        "user_screen_name": screen,
        "user_location": user.get("location"),
        "user_followers": user.get("followers_count"),
        "reply_count": t.get("reply_count"),
        "retweet_count": t.get("retweet_count"),
        "like_count": t.get("favorite_count"),
        "quote_count": t.get("quote_count"),
        "in_reply_to_id": t.get("in_reply_to_status_id_str"),
        "is_quote": t.get("is_quote_status"),
        "url": f"https://x.com/{screen or 'i'}/status/{t.get('id_str')}",
        "window": window_key,
    }


def collect_window(session, start, end, cap_tweets, state, known, writer, f):
    key = start.strftime("%Y-%m")
    w = state["windows"].setdefault(key, {"done": False, "billed": 0, "saved": 0, "max_id": None, "cursor": None})
    base = f"{QUERY} since_time:{int(start.timestamp())} until_time:{int(end.timestamp())}"

    while w["billed"] < cap_tweets:
        query = base + (f" max_id:{w['max_id']}" if w["max_id"] else "")
        data = fetch(session, query, w["cursor"])
        tweets = data.get("tweets") or []
        if not tweets:
            # The API occasionally returns an empty page mid-stream; confirm before giving up.
            time.sleep(5)
            data = fetch(session, query, w["cursor"])
            tweets = data.get("tweets") or []

        state["billed_tweets"] += len(tweets)
        w["billed"] += len(tweets)

        new = 0
        for t in tweets:
            tid = t.get("id_str")
            if not tid or tid in known:
                continue
            known.add(tid)
            writer.writerow(to_row(t, key))
            new += 1
        f.flush()
        w["saved"] += new

        if not tweets:
            w["done"] = True  # nothing older left in this window
            save_state(state)
            break

        lowest = min(int(t["id_str"]) for t in tweets if t.get("id_str"))
        w["cursor"] = data.get("next_cursor")
        if not w["cursor"]:
            # Twitter often stops issuing cursors on Latest; continue below the oldest tweet seen.
            w["max_id"] = str(lowest - 1)
        save_state(state)
        print(f"  {key}: +{new} new ({len(tweets)} returned) | window saved {w['saved']} | "
              f"total spent ${state['billed_tweets'] * PRICE_PER_TWEET:.2f}")

    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, required=True, help="max USD to spend, across all runs")
    ap.add_argument("--start", default="2023-01-01", help="YYYY-MM-DD (UTC)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD (UTC), default today")
    args = ap.parse_args()

    key = os.getenv("SOCIALDATA_API_KEY")
    if not key:
        raise SystemExit(f"SOCIALDATA_API_KEY not found. Add it to {ROOT / '.env'}")

    utc = dt.timezone.utc
    start = dt.datetime.fromisoformat(args.start).replace(tzinfo=utc)
    end = (dt.datetime.fromisoformat(args.end).replace(tzinfo=utc) if args.end
           else dt.datetime.now(utc).replace(hour=0, minute=0, second=0, microsecond=0))
    budget_tweets = int(args.budget / PRICE_PER_TWEET)

    state = load_state()
    known = load_known_ids()
    windows = [w for w in month_windows(start, end)
               if not state["windows"].get(w[0].strftime("%Y-%m"), {}).get("done")]
    print(f"{len(known)} tweet IDs already on disk. {len(windows)} windows to do. "
          f"Spent so far ${state['billed_tweets'] * PRICE_PER_TWEET:.2f} of ${args.budget:.2f}.")

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Accept": "application/json"})

    new_file = not OUT.exists()
    with OUT.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        try:
            # Newest first, so the most relevant data arrives even if the budget runs out.
            for i, (ws, we) in enumerate(reversed(windows)):
                remaining = budget_tweets - state["billed_tweets"]
                if remaining <= 0:
                    print("Budget reached.")
                    break
                w = state["windows"].get(ws.strftime("%Y-%m"), {"billed": 0})
                cap = w["billed"] + remaining // (len(windows) - i)
                print(f"{ws:%Y-%m}: cap {cap} tweets (${cap * PRICE_PER_TWEET:.2f})")
                collect_window(session, ws, we, cap, state, known, writer, f)
        except OutOfCredit as e:
            print(f"Out of SocialData credit: {e}")
        except KeyboardInterrupt:
            print("Interrupted; progress saved. Re-run to resume.")
        finally:
            save_state(state)

    print(f"Done. Spent ${state['billed_tweets'] * PRICE_PER_TWEET:.2f}. "
          f"Saved {sum(w['saved'] for w in state['windows'].values())} new tweets to {OUT.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
