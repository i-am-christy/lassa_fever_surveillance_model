import json
import datetime as dt
import time
from pathlib import Path

import requests

API = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERY = '("lassa fever") sourcelang:english'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "gdelt" / "articles.jsonl"
STATE = ROOT / "data" / "raw" / "gdelt" / "state.json"

DAYS_BACK = 90          # DOC API only reaches back about 3 months
MIN_WINDOW = dt.timedelta(hours=1)
SLEEP_SECONDS = 6       # GDELT asks for one request every 5 seconds
MAX_RETRIES = 5
CAP = 250               # GDELT returns at most 250 articles per request


def fmt(d):
    return d.strftime("%Y%m%d%H%M%S")


def load_state():
    if STATE.exists():
        return set(json.loads(STATE.read_text())["done"])
    return set()


def save_state(done):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"done": sorted(done)}))


def fetch(start, end):
    params = {
        "query": QUERY,
        "mode": "artlist",
        "maxrecords": CAP,
        "format": "json",
        "startdatetime": fmt(start),
        "enddatetime": fmt(end),
        "sort": "datedesc",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(SLEEP_SECONDS)
        r = requests.get(API, params=params, timeout=60)
        if r.status_code == 429:
            wait = 30 * attempt
            print(f"  429 rate limit, waiting {wait}s (attempt {attempt})")
            time.sleep(wait)
            continue
        r.raise_for_status()
        try:
            return r.json().get("articles", [])
        except ValueError:
            # GDELT sometimes returns an empty body when nothing matches
            return []
    raise RuntimeError(f"Gave up after {MAX_RETRIES} tries: {start} to {end}")


def collect(start, end, done, out):
    key = f"{fmt(start)}_{fmt(end)}"
    if key in done:
        return

    articles = fetch(start, end)

    # If a window hits the cap, it may have dropped articles.
    # Split it in half and fetch each half.
    if len(articles) >= CAP and (end - start) > MIN_WINDOW:
        mid = start + (end - start) / 2
        print(f"  {key} hit the cap, splitting")
        collect(start, mid, done, out)
        collect(mid, end, done, out)
        return

    for a in articles:
        a["query_window"] = key
        out.write(json.dumps(a, ensure_ascii=False) + "\n")
    out.flush()

    done.add(key)
    save_state(done)
    print(f"  {key}: {len(articles)} articles")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = load_state()

    # Align to midnight UTC so window keys are the same on every run
    today = dt.datetime.now(dt.timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0, tzinfo=None
    )
    start_all = today - dt.timedelta(days=DAYS_BACK)

    with OUT.open("a", encoding="utf-8") as out:
        day = start_all
        while day < today:
            nxt = day + dt.timedelta(days=1)
            collect(day, nxt, done, out)
            day = nxt

    print(f"Finished. Completed windows: {len(done)}")


if __name__ == "__main__":
    main()