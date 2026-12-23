"""Sample the tweets to annotate for relevance and NER.

Reads the output of src/preprocessing/clean_label_lassa.py and writes
data/labeled/annotation_pool.csv. Each year gets an equal share, so quiet years
are not drowned out by 2018 and 2020; within a year the sample keeps the mix of
source_type and primary_topic. Repeated texts and tweets already in
data/labeled/tweets_labeled.csv are left out.

Usage:
    python src/preprocessing/clean_label_lassa.py      # if data/processed/ is empty
    python src/labeling/build_annotation_pool.py
    python src/labeling/build_annotation_pool.py --size 3000 --seed 7
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data" / "processed" / "tweets_clean_labeled.csv"
ALREADY_LABELED = ROOT / "data" / "labeled" / "tweets_labeled.csv"
OUT = ROOT / "data" / "labeled" / "annotation_pool.csv"
COLUMNS = ["tweet_id", "created_at", "year", "user_screen_name", "source_type", "primary_topic", "text_ner"]


def allocate(weights: pd.Series, n: int) -> pd.Series:
    """Split n across groups in proportion to their weights (largest remainder)."""
    raw = weights / weights.sum() * n
    alloc = raw.astype(int)
    for k in (raw - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not CLEANED.exists():
        raise SystemExit(f"{CLEANED.relative_to(ROOT)} not found. Run src/preprocessing/clean_label_lassa.py first.")
    df = pd.read_csv(CLEANED, dtype={"tweet_id": str}, low_memory=False)
    done = set(pd.read_csv(ALREADY_LABELED, dtype={"id": str})["id"])
    df = df[~df["is_duplicate_text"] & ~df["tweet_id"].isin(done)]
    print(f"{len(df):,} candidate tweets (English, 3+ words, no repeated text, not already labeled)")

    years = df.groupby("year").size()
    per_year = allocate(pd.Series(1, index=years.index), args.size).clip(upper=years)  # every year has >1,000
    parts = []
    for year, n_year in per_year.items():
        d = df[df["year"] == year]
        cells = d.groupby(["source_type", "primary_topic"]).size()
        for (src, topic), n in allocate(cells, n_year).items():
            if n:
                cell = d[(d["source_type"] == src) & (d["primary_topic"] == topic)]
                parts.append(cell.sample(n, random_state=args.seed))
    pool = pd.concat(parts).sample(frac=1, random_state=args.seed)[COLUMNS]  # shuffle so batches mix years

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pool.to_csv(OUT, index=False)
    print(f"Saved {len(pool):,} tweets to {OUT.relative_to(ROOT)}")
    print(pool.groupby("year").size().to_string())


if __name__ == "__main__":
    main()
