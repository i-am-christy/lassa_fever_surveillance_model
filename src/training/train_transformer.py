#!/usr/bin/env python3
"""Fine-tune a transformer that does both jobs: relevance and entity tagging.

One encoder with two heads:
    relevance  a classifier on the first token (<s>): relevant / irrelevant
    entities   a token classifier with BIO tags for LOC, ORG and FAC

Several encoders are trained in turn and compared on the validation split; the best
one is scored once on the test split (the 2,000-tweet sample) with the same metrics as
train_baseline.py, and saved.

Runs on Kaggle (GPU, data from the private dataset attached to the kernel) or locally:
    python src/training/train_transformer.py                         # all models, full data
    python src/training/train_transformer.py --models optimum-intel-internal-testing/tiny-random-xlm-roberta \
        --max-train 64 --epochs 1                                     # quick check that it runs

Push to Kaggle:  see src/training/kaggle/README.md
"""
import argparse
import glob
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ENTITY_TYPES = ("LOC", "ORG", "FAC")
TAGS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
TAG_ID = {t: i for i, t in enumerate(TAGS)}
DEFAULT_MODELS = [
    "xlm-roberta-base",                       # multilingual, strong on names
    "Davlan/afro-xlmr-base",                  # XLM-R adapted to African languages and Nigerian English
    "cardiffnlp/twitter-xlm-roberta-base",    # XLM-R further trained on tweets
]
ON_KAGGLE = os.path.exists("/kaggle/working")


def find_data(cli_dir):
    if cli_dir:
        return Path(cli_dir)
    hits = glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
    if hits:
        return Path(hits[0]).parent
    return Path(__file__).resolve().parents[2] / "data" / "processed" / "training"


def load(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------- encoding

def encode(rows, tok, max_len, stride):
    """Tokenize into windows and turn character spans into BIO tag ids per token (-100 = ignore).

    Long tweets are cut into overlapping windows of max_len tokens (stride tokens shared
    between neighbours), so entities late in a long post are still seen. Offsets stay in
    the coordinates of the whole text. Only a tweet's first window carries the relevance
    label; later windows have relevant = -100.
    """
    enc = tok([r["text"] for r in rows], truncation=True, max_length=max_len, stride=stride,
              return_overflowing_tokens=True, return_offsets_mapping=True)
    windows, seen = [], set()
    for ids, am, offsets, i in zip(enc["input_ids"], enc["attention_mask"], enc["offset_mapping"],
                                   enc["overflow_to_sample_mapping"]):
        r = rows[i]
        tags = []
        for s, e in offsets:
            if s == e:                       # special tokens
                tags.append(-100)
                continue
            label = "O"
            for es, ee, lab in r["entities"]:
                if s < ee and e > es:        # token overlaps the span
                    label = ("B-" if s <= es else "I-") + lab
                    break
            tags.append(TAG_ID[label])
        windows.append({"sample": i, "input_ids": ids, "attention_mask": am, "offsets": offsets, "tags": tags,
                        "relevant": r["relevant"] if i not in seen else -100})
        seen.add(i)
    return windows


def merge_windows(windows, tag_ids, n_samples):
    """Per tweet: (offsets, tags) over the whole text, each token taken from the window
    where it sits furthest from an edge."""
    best = [dict() for _ in range(n_samples)]
    for w, tags in zip(windows, tag_ids):
        real = [j for j, (s, e) in enumerate(w["offsets"]) if s != e]
        if not real:
            continue
        lo, hi = real[0], real[-1]
        for j in real:
            key, margin = tuple(w["offsets"][j]), min(j - lo, hi - j)
            if key not in best[w["sample"]] or margin > best[w["sample"]][key][0]:
                best[w["sample"]][key] = (margin, tags[j])
    out = []
    for d in best:
        keys = sorted(d)
        out.append((keys, [d[k][1] for k in keys]))
    return out


def decode(text, offsets, tag_ids):
    """BIO tags per token -> [[start, end, label], ...] character spans."""
    spans, cur = [], None
    for (s, e), t in zip(offsets, tag_ids):
        if s == e:
            continue
        tag = TAGS[t]
        if tag == "O":
            cur = None
            continue
        pre, lab = tag.split("-")
        if pre == "I" and cur is not None and cur[2] == lab:
            cur[1] = e
        else:                                 # B, or an I that does not continue a span
            cur = [s, e, lab]
            spans.append(cur)
    out = []
    for s, e, lab in spans:                   # tokens may carry a leading space
        while s < e and text[s].isspace():
            s += 1
        out.append([s, e, lab])
    return out


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    am = torch.zeros((len(batch), n), dtype=torch.long)
    tags = torch.full((len(batch), n), -100)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        am[i, :k] = torch.tensor(b["attention_mask"])
        tags[i, :k] = torch.tensor(b["tags"])
    return ids, am, tags, torch.tensor([b["relevant"] for b in batch])


# ---------------------------------------------------------------- model

class RelevanceAndEntities(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.relevance = nn.Linear(h, 2)
        self.entities = nn.Linear(h, len(TAGS))

    def forward(self, ids, am):
        x = self.dropout(self.encoder(input_ids=ids, attention_mask=am).last_hidden_state)
        return self.relevance(x[:, 0]), self.entities(x)


# ---------------------------------------------------------------- metrics (same as train_baseline.py)

def relevance_metrics(y, prob):
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score)
    pred = (prob >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1,
            "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def span_prf(gold, pred):
    out = {}
    for lab in (*ENTITY_TYPES, "ALL"):
        tp = fp = fn = 0
        for g, p in zip(gold, pred):
            gs = {tuple(s) for s in g if lab == "ALL" or s[2] == lab}
            ps = {tuple(s) for s in p if lab == "ALL" or s[2] == lab}
            tp, fp, fn = tp + len(gs & ps), fp + len(ps - gs), fn + len(gs - ps)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[lab] = {"precision": prec, "recall": rec,
                    "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "support": tp + fn}
    return out


def location_accuracy(rows, pred_spans):
    """Relevant tweets: is the first predicted place one of the gold places (or none when there is none)?"""
    hit = n = 0
    for r, spans in zip(rows, pred_spans):
        if not r["relevant"]:
            continue
        gold = {r["text"][s:e].lower() for s, e, lab in r["entities"] if lab == "LOC"}
        loc = next((r["text"][s:e] for s, e, lab in spans if lab == "LOC"), None)
        n += 1
        hit += (loc is None and not gold) or (loc is not None and loc.lower() in gold)
    return hit / n


# ---------------------------------------------------------------- train / evaluate

@torch.no_grad()
def predict(model, data, rows, device, batch_size, pad_id):
    """Relevance probability (from each tweet's first window) and entity spans (all windows)."""
    model.eval()
    probs = [None] * len(rows)
    tag_ids = []
    for i in range(0, len(data), batch_size):
        chunk = data[i:i + batch_size]
        ids, am, _, _ = collate(chunk, pad_id)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            rel, ent = model(ids.to(device), am.to(device))
        p = torch.softmax(rel.float(), -1)[:, 1].tolist()
        for w, pw, tags in zip(chunk, p, ent.argmax(-1).tolist()):
            if probs[w["sample"]] is None:
                probs[w["sample"]] = pw
            tag_ids.append(tags[:len(w["input_ids"])])
    merged = merge_windows(data, tag_ids, len(rows))
    spans = [decode(r["text"], offs, tags) for r, (offs, tags) in zip(rows, merged)]
    return np.array(probs), spans


def evaluate(model, data, rows, device, args, pad_id):
    prob, spans = predict(model, data, rows, device, args.batch_size * 2, pad_id)
    rel = relevance_metrics(np.array([r["relevant"] for r in rows]), prob)
    ent = span_prf([r["entities"] for r in rows], spans)
    return {"relevance": rel, "entities": ent, "location_accuracy_on_relevant": location_accuracy(rows, spans),
            "score": (rel["f1"] + ent["ALL"]["f1"]) / 2}, prob, spans


def train_one(name, rows, args, device):
    print(f"\n=== {name}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    data = {k: encode(v, tok, args.max_len, args.stride) for k, v in rows.items()}
    print({k: len(v) for k, v in data.items()}, "windows", flush=True)
    # Ceiling: how many gold spans survive tokenization, windowing and decoding
    merged = merge_windows(data["val"], [[max(t, 0) for t in w["tags"]] for w in data["val"]], len(rows["val"]))
    ceiling = span_prf([r["entities"] for r in rows["val"]],
                       [decode(r["text"], o, t) for r, (o, t) in zip(rows["val"], merged)])["ALL"]["f1"]
    print(f"span F1 ceiling after tokenization (val): {ceiling:.3f}", flush=True)

    model = RelevanceAndEntities(name).to(device)
    pad_id = tok.pad_token_id
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    body = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
                            weight_decay=0.01)
    steps = math.ceil(len(data["train"]) / args.batch_size) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss(ignore_index=-100)

    best, best_state, history = -1, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(data["train"])))
        random.shuffle(order)
        t0, total = time.time(), 0.0
        for i in range(0, len(order), args.batch_size):
            ids, am, tags, rel = collate([data["train"][j] for j in order[i:i + args.batch_size]], pad_id)
            ids, am, tags, rel = ids.to(device), am.to(device), tags.to(device), rel.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                rel_logits, ent_logits = model(ids, am)
                loss = ce(ent_logits.float().view(-1, len(TAGS)), tags.view(-1))
                if (rel != -100).any():      # a batch of only later windows has no relevance label
                    loss = loss + ce(rel_logits.float(), rel)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        m, _, _ = evaluate(model, data["val"], rows["val"], device, args, pad_id)
        history.append({"epoch": epoch, "train_loss": total / max(1, len(order) / args.batch_size),
                        "val_relevance_f1": m["relevance"]["f1"], "val_entity_f1": m["entities"]["ALL"]["f1"]})
        print(f"epoch {epoch}  loss {history[-1]['train_loss']:.3f}  val relevance F1 {m['relevance']['f1']:.3f}  "
              f"entity F1 {m['entities']['ALL']['f1']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if m["score"] > best:
            best, best_val = m["score"], m
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok, {"val": best_val, "history": history, "span_ceiling_val": ceiling}, data, pad_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--data", help="folder with train/val/test.jsonl")
    ap.add_argument("--out", default="/kaggle/working" if ON_KAGGLE else "models/transformer")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=256, help="tokens per window")
    ap.add_argument("--stride", type=int, default=64, help="tokens shared by neighbouring windows")
    ap.add_argument("--max-train", type=int, help="use only the first N rows of each split (quick checks)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    src = find_data(args.data)
    rows = {k: load(src / f"{k}.jsonl", args.max_train) for k in ("train", "val", "test")}
    print({k: len(v) for k, v in rows.items()}, "from", src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results, best = {}, None
    for name in args.models:
        try:
            model, tok, res, data, pad_id = train_one(name, rows, args, device)
        except Exception as e:  # a model that fails to download should not sink the run
            print(f"{name} failed: {e!r}", flush=True)
            results[name] = {"error": repr(e)}
            continue
        results[name] = res
        if best is None or res["val"]["score"] > results[best[0]]["val"]["score"]:
            if best is not None:
                del best
            best = (name, model, tok, data, pad_id)
        else:
            del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best is None:
        raise SystemExit(f"every model failed: {results}")
    name, model, tok, data, pad_id = best
    test, prob, spans = evaluate(model, data["test"], rows["test"], device, args, pad_id)
    report = {"chosen": name, "test": test, "models": results,
              "settings": {k: v for k, v in vars(args).items() if k != "out"}, "tags": TAGS}
    (out / "transformer_metrics.json").write_text(json.dumps(report, indent=2))
    with open(out / "test_predictions.jsonl", "w", encoding="utf-8") as f:
        for r, p, s in zip(rows["test"], prob, spans):
            f.write(json.dumps({"tweet_id": r["tweet_id"], "relevant": r["relevant"], "prob": round(float(p), 4),
                                "gold": r["entities"], "pred": s}) + "\n")

    mdir = out / "model"
    mdir.mkdir(exist_ok=True)
    tok.save_pretrained(mdir)
    model.encoder.config.save_pretrained(mdir)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
               mdir / "weights_fp16.pt")
    (mdir / "labels.json").write_text(json.dumps({"base_model": name, "tags": TAGS, "max_len": args.max_len,
                                                "stride": args.stride}))

    r, e = test["relevance"], test["entities"]
    print(f"\nChosen on validation: {name}")
    print(f"TEST relevance  acc {r['accuracy']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}  "
          f"F1 {r['f1']:.3f}  ROC AUC {r['roc_auc']:.3f}")
    for lab, m in e.items():
        print(f"TEST entities {lab:4} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  (n={m['support']})")
    print(f"TEST location correct on relevant tweets: {test['location_accuracy_on_relevant']:.1%}")
    print("saved to", out)


if __name__ == "__main__":
    main()
