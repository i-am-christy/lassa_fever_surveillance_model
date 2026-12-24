#!/usr/bin/env python3
"""Turn the labeled SocialData tweets into train / validation / test files.

Input:
    data/labeled/ner_annotations.jsonl        relevance + entity spans (compile_annotations.py)
    data/labeled/tweets_labeled_socialdata.csv the original tweet text, for bag-of-words models

Output (data/processed/training/, gitignored; re-run this script to rebuild):
    train.jsonl, val.jsonl, test.jsonl        one tweet per line:
        {"tweet_id", "text", "text_raw", "relevant", "entities": [[start, end, label], ...],
         "group", "year"}
        text      = text_ner (case and punctuation kept; use it for NER and transformers;
                    entity offsets point into it)
        text_raw  = the tweet as posted (what the API receives; use it for TF-IDF models
                    together with the same preprocessing the API applies)
    split_stats.json                          sizes and label balance per split

How the split works
    test   the 2,000-tweet sample. It was reviewed most closely and is stratified by year.
    train / val   the rest, split 90 / 10 by group, never splitting a group.

    A group is a set of tweets that are copies or near-copies of one another: an
    exact repeat (copy_of), or the same first or last 60 letters and digits (the same
    headline with a different ending, a weekly report template). Rest tweets in a
    group that contains a sample tweet are left out, so no test text is seen in
    training.

Usage:
    python src/preprocessing/prepare_training_data.py
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NER = ROOT / "data" / "labeled" / "ner_annotations.jsonl"
REL = ROOT / "data" / "labeled" / "tweets_labeled_socialdata.csv"
OUT = ROOT / "data" / "processed" / "training"
VAL_SHARE = 0.10
SEED = 42
AFFIX = 60  # letters and digits compared at the start and end of a tweet


def norm(text):
    return re.sub(r"[\W_]+", "", text.lower())


def group_ids(recs):
    """Union-find over exact copies and shared starts / ends."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for r in recs:
        tid = "id:" + r["tweet_id"]
        find(tid)
        if r.get("copy_of"):
            union(tid, "id:" + r["copy_of"])
        n = norm(r["text"])
        if len(n) >= AFFIX // 2:  # short texts would merge unrelated tweets
            union(tid, "start:" + n[:AFFIX])
            union(tid, "end:" + n[-AFFIX:])
    roots = {r["tweet_id"]: find("id:" + r["tweet_id"]) for r in recs}
    # Stable, readable group ids: the smallest tweet id in the group
    members = defaultdict(list)
    for tid, root in roots.items():
        members[root].append(tid)
    name = {root: min(tids, key=int) for root, tids in members.items()}
    return {tid: name[root] for tid, root in roots.items()}


def main():
    with open(NER, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    raw = pd.read_csv(REL, dtype=str, keep_default_na=False).set_index("id")
    groups = group_ids(recs)

    sample_groups = {groups[r["tweet_id"]] for r in recs if r["subset"] == "sample"}
    rest_groups = sorted({groups[r["tweet_id"]] for r in recs
                          if r["subset"] == "rest" and groups[r["tweet_id"]] not in sample_groups}, key=int)
    random.Random(SEED).shuffle(rest_groups)
    val_groups = set(rest_groups[:round(len(rest_groups) * VAL_SHARE)])

    splits = defaultdict(list)
    excluded = 0
    for r in recs:
        g = groups[r["tweet_id"]]
        if r["subset"] == "sample":
            split = "test"
        elif g in sample_groups:
            excluded += 1
            continue
        else:
            split = "val" if g in val_groups else "train"
        splits[split].append({
            "tweet_id": r["tweet_id"],
            "text": r["text"],
            "text_raw": raw.at[r["tweet_id"], "text"],
            "relevant": r["relevant"],
            "entities": r["entities"],
            "group": g,
            "year": int(raw.at[r["tweet_id"], "createdAt"][:4]),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"excluded_near_copies_of_test": excluded}
    for split in ("train", "val", "test"):
        rows = splits[split]
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        ents = Counter(e[2] for row in rows for e in row["entities"])
        stats[split] = {"tweets": len(rows), "relevant": sum(r["relevant"] for r in rows),
                        "groups": len({r["group"] for r in rows}), "entities": dict(ents)}
    leak = ({r["group"] for r in splits["train"]} & {r["group"] for r in splits["val"]},
            {r["group"] for r in splits["train"] + splits["val"]} & {r["group"] for r in splits["test"]})
    assert not leak[0] and not leak[1], "a group is in two splits"
    (OUT / "split_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"Left out {excluded} rest tweets that are near-copies of test tweets")
    for split in ("train", "val", "test"):
        s = stats[split]
        print(f"{split:5} {s['tweets']:6,} tweets  {s['relevant'] / s['tweets']:.1%} relevant  "
              f"{s['groups']:6,} groups  {s['entities']}")
    print(f"Saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
