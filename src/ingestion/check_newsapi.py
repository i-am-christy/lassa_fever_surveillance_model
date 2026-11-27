import json
from pathlib import Path
from collections import Counter

rows = [json.loads(l) for l in open(Path(__file__).resolve().parents[2] / "data" / "raw" / "newsapi_articles.jsonl", encoding="utf-8")]
urls = {r["url"] for r in rows}
stories = {r.get("story_key") or f'{(r.get("source") or {}).get("name")}|{r.get("title")}' for r in rows}
print("Rows:", len(rows))
print("Distinct URLs:", len(urls))
print("Distinct stories:", len(stories))
print("Ebola flagged:", sum(r.get("ebola_mentioned", False) for r in rows))