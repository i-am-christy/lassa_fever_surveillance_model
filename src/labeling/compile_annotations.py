"""Combine annotator batches into the final relevance and NER files.

Inputs (data/labeled/):
    annotation_pool.csv              the 2,000-tweet sample (build_annotation_pool.py)
    annotation_pool_rest.csv         optional: every other cleaned tweet (build_annotation_pool.py --rest);
                                     rows with copy_of set take the labels of that tweet
    annotations/batch_*.jsonl        sample batches: {"tweet_id", "relevant", "entities": [[text, label], ...]}
    annotations/rest_*.jsonl         batches for the rest, same format
    annotations/adjudicated.jsonl    optional: final labels for tweets where two annotators disagreed

Outputs (data/labeled/):
    ner_annotations.jsonl            {"tweet_id", "text", "relevant", "entities": [[start, end, label], ...],
                                      "subset": "sample"|"rest", "label_source": "annotated"|"copy",
                                      "copy_of": id of the tweet whose labels a copy takes, else null}
    tweets_labeled_socialdata.csv    relevance labels, same core columns as tweets_labeled.csv, plus subset

The sample was reviewed most closely; use it as the test set, and leave out of training
the rest tweets whose copy_of is a sample tweet (they repeat its text).

Some tweets are in two batches. The script reports how often the two annotators
agree, and refuses to finish while a disagreement has no adjudicated label.

Usage:
    python src/labeling/compile_annotations.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELED = ROOT / "data" / "labeled"
POOL = LABELED / "annotation_pool.csv"
POOL_REST = LABELED / "annotation_pool_rest.csv"
BATCHES = LABELED / "annotations"
ADJUDICATED = BATCHES / "adjudicated.jsonl"
RAW = ROOT / "data" / "raw" / "lassa_tweets_socialdata.csv"
OUT_NER = LABELED / "ner_annotations.jsonl"
OUT_REL = LABELED / "tweets_labeled_socialdata.csv"
LABELS = {"LOC", "FAC", "ORG"}

# A bare state name is a place even when it is the subject ("Benue State, WHO expands...").
# Only names with a government word ("Edo govt", "Ondo State Government") are ORG.
NIGERIAN_STATES = (
    "Abia|Adamawa|Akwa Ibom|Anambra|Bauchi|Bayelsa|Benue|Borno|Cross River|Delta|Ebonyi|Edo|Ekiti|"
    "Enugu|Gombe|Imo|Jigawa|Kaduna|Kano|Katsina|Kebbi|Kogi|Kwara|Lagos|Nasarawa|Niger|Ogun|Ondo|"
    "Osun|Oyo|Plateau|Rivers|Sokoto|Taraba|Yobe|Zamfara|FCT")
BARE_STATE = re.compile(rf"(?:{NIGERIAN_STATES})(?: State)?", re.I)
# Hotels and other venues are not entities (the guideline was added after the first rest batches).
VENUE = re.compile(r"\b(hotel|hilton|sheraton)\b", re.I)


def normalize(rec):
    """Apply labelling conventions that annotators may have applied differently."""
    rec["entities"] = [[name, "LOC" if label == "ORG" and BARE_STATE.fullmatch(name) else label]
                       for name, label in rec.get("entities", []) if not VENUE.search(name)]
    return rec


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(rec, text, where):
    """Return a list of problems with one annotation."""
    problems = []
    if rec.get("relevant") not in (0, 1):
        problems.append(f"{where}: relevant must be 0 or 1")
    for ent in rec.get("entities", []):
        if len(ent) != 2 or ent[1] not in LABELS:
            problems.append(f"{where}: bad entity {ent}")
        elif ent[0] not in text:
            problems.append(f"{where}: entity {ent[0]!r} not in text")
    return problems


# A place name that is part of a disease name ("Lassa fever", "Omsk haemorrhagic fever")
# is not a location, even when the same tweet also names the place.
DISEASE_AFTER = re.compile(r"\s*(fever|virus|ha?emorrhagic|disease|lasv)\b", re.I)


def to_spans(text, entities):
    """Every whole-word occurrence of each entity string, longest first, without overlaps."""
    taken = [False] * len(text)
    spans = []
    for name, label in sorted({(e[0], e[1]) for e in entities}, key=lambda e: -len(e[0])):
        for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            if label == "LOC" and DISEASE_AFTER.match(text, m.end()):
                continue
            if not any(taken[m.start():m.end()]):
                spans.append([m.start(), m.end(), label])
                taken[m.start():m.end()] = [True] * (m.end() - m.start())
    return sorted(spans)


def entity_set(rec):
    return {(e[0], e[1]) for e in rec.get("entities", [])}


def report_agreement(pairs, name):
    """Print relevance agreement (and Cohen's kappa) and entity F1 between two annotators."""
    if not pairs:
        return
    rel_a = [p[0]["relevant"] for p in pairs.values()]
    rel_b = [p[1]["relevant"] for p in pairs.values()]
    n = len(pairs)
    agree = sum(a == b for a, b in zip(rel_a, rel_b)) / n
    pa, pb = sum(rel_a) / n, sum(rel_b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    kappa = (agree - chance) / (1 - chance) if chance < 1 else 1.0
    tp = sum(len(entity_set(a) & entity_set(b)) for a, b in pairs.values())
    fa = sum(len(entity_set(a) - entity_set(b)) for a, b in pairs.values())
    fb = sum(len(entity_set(b) - entity_set(a)) for a, b in pairs.values())
    f1 = 2 * tp / (2 * tp + fa + fb) if tp + fa + fb else 1.0
    print(f"Double-annotated tweets ({name}): {n}")
    print(f"  relevance agreement {agree:.1%}, Cohen's kappa {kappa:.2f}")
    print(f"  entity agreement (F1 on exact text + label) {f1:.2f}")


def main():
    pool = pd.read_csv(POOL, dtype=str).assign(subset="sample", copy_of="")
    if POOL_REST.exists():
        rest = pd.read_csv(POOL_REST, dtype=str, keep_default_na=False).assign(subset="rest")
        pool = pd.concat([pool, rest], ignore_index=True)
    pool = pool.set_index("tweet_id")
    texts = pool["text_ner"].to_dict()
    copy_of = {t: o for t, o in pool["copy_of"].items() if o}

    by_id, problems = {}, []
    for path in sorted(BATCHES.glob("batch_*.jsonl")) + sorted(BATCHES.glob("rest_*.jsonl")):
        for i, rec in enumerate(read_jsonl(path), 1):
            tid = str(rec["tweet_id"])
            where = f"{path.name}:{i}"
            if tid not in texts:
                problems.append(f"{where}: tweet_id {tid} not in the pool")
                continue
            problems += check(rec, texts[tid], where)
            by_id.setdefault(tid, []).append(normalize(rec))
    missing = set(texts) - set(by_id) - set(copy_of)
    if missing:
        problems.append(f"{len(missing)} pool tweets have no annotation, e.g. {sorted(missing)[:3]}")
    if problems:
        print("\n".join(problems[:50]))
        sys.exit(f"{len(problems)} problems; fix the batch files and re-run.")

    # Agreement on tweets annotated twice
    pairs = {t: recs[:2] for t, recs in by_id.items() if len(recs) >= 2}
    for name in ("sample", "rest"):
        report_agreement({t: p for t, p in pairs.items() if pool.at[t, "subset"] == name}, name)

    adjudicated = ({str(r["tweet_id"]): normalize(r) for r in read_jsonl(ADJUDICATED)}
                   if ADJUDICATED.exists() else {})
    for tid, rec in adjudicated.items():
        problems += check(rec, texts[tid], f"{ADJUDICATED.name}:{tid}")

    final, unresolved = {}, []
    for tid, recs in by_id.items():
        if tid in adjudicated:
            final[tid] = adjudicated[tid]
        elif len(recs) == 1 or (recs[0]["relevant"] == recs[1]["relevant"]
                                and entity_set(recs[0]) == entity_set(recs[1])):
            final[tid] = recs[0]
        else:
            unresolved.append(tid)
    for tid, orig in copy_of.items():
        if orig in final:
            final[tid] = final[orig]
        else:
            problems.append(f"copy {tid}: original {orig} has no label")
    if problems or unresolved:
        print("\n".join(problems[:50]))
        if unresolved:
            print(f"{len(unresolved)} disagreements need a label in {ADJUDICATED.relative_to(ROOT)}, "
                  f"e.g. {unresolved[:5]}")
        sys.exit(1)

    with open(OUT_NER, "w", encoding="utf-8", newline="\n") as f:
        for tid in pool.index:
            text = texts[tid]
            rec = final[tid]
            f.write(json.dumps({"tweet_id": tid, "text": text, "relevant": rec["relevant"],
                                "entities": to_spans(text, rec["entities"]),
                                "subset": pool.at[tid, "subset"],
                                "label_source": "copy" if tid in copy_of else "annotated",
                                "copy_of": copy_of.get(tid)},
                               ensure_ascii=False) + "\n")

    raw = pd.read_csv(RAW, dtype=str).set_index("tweet_id")
    rel = pd.DataFrame({
        "id": pool.index,
        "url": raw.loc[pool.index, "url"].values,
        "text": raw.loc[pool.index, "text"].values,
        "createdAt": pool["created_at"].values,
        "lang": raw.loc[pool.index, "lang"].values,
        "userLocation": raw.loc[pool.index, "user_location"].values,
        "label": [final[t]["relevant"] for t in pool.index],
        "subset": pool["subset"].values,
    })
    rel.to_csv(OUT_REL, index=False, encoding="utf-8")

    counts = Counter(s[2] for t in pool.index for s in to_spans(texts[t], final[t]["entities"]))
    print(f"Saved {len(pool):,} tweets: {rel['label'].sum():,} relevant, {(rel['label'] == 0).sum():,} irrelevant")
    print(f"Entity spans: {dict(counts)}")
    print(f"  {OUT_NER.relative_to(ROOT)}\n  {OUT_REL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
