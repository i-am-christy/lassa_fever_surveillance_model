#!/usr/bin/env python3
"""Shrink the trained transformer so the API fits a 512 MB free host.

1. Vocabulary: keep only the word pieces our tweets use, the first --top ids of the base
   vocabulary (very common pieces) and every single Latin, Greek or Cyrillic character
   or punctuation mark. The embedding table is 70% of XLM-R's weights, and the full
   tokenizer alone takes about 210 MB of memory, so both are cut to the kept pieces.
   The tokenizer always picks its best-scoring segmentation, so text whose pieces are
   all kept is segmented exactly as before; other words fall back to smaller kept
   pieces instead of <unk>.
2. ONNX export with the weights stored in fp16, each cast to fp32 just before the node
   that uses it. The weights go in a separate file (model.onnx.data) so onnxruntime can
   load them without a second copy. The API then needs onnxruntime and tokenizers, not
   PyTorch, and runs with graph optimizations off (constant folding would cast every
   weight up front) in priority order (casts run when needed).
3. Scores the result on the test split with the same metrics as training.

Why not int8: dynamic int8 quantization of the encoder kept relevance (F1 0.90-0.93)
but cut entity F1 from 0.87 to 0.56-0.74 on 400 test tweets, whatever the settings
(per channel, reduced range, unsigned, weight-only). fp16 keeps the accuracy.

Input:  models/transformer/model/ (train_transformer.py output)
Output: models/onnx/{model.onnx, model.onnx.data, tokenizer.json, labels.json}, reports/onnx_metrics_<vocab-from>.json

Usage:
    python src/training/export_onnx.py                       # vocabulary from all labeled tweets (ship this)
    python src/training/export_onnx.py --vocab-from train --out models/onnx_train
                                                             # vocabulary from train only (honest test score)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "src" / "training"))
from train_transformer import location_accuracy, relevance_metrics, span_prf  # noqa: E402

SRC = ROOT / "models" / "transformer" / "model"
OUT = ROOT / "models" / "onnx"
DATA = ROOT / "data" / "processed" / "training"


def load(split):
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def kept_ids(tok, splits, top):
    keep = set(range(top))
    for piece, i in tok.get_vocab().items():   # single characters, so no common text becomes <unk>
        ch = piece.lstrip("\u2581")
        if len(ch) == 1 and ord(ch) < 0x0530:
            keep.add(i)
    for split in splits:
        for ids in tok([r["text"] for r in load(split)])["input_ids"]:
            keep.update(ids)
    keep.update(tok.all_special_ids)
    return np.array(sorted(keep), dtype=np.int64)


def write_tokenizer(src, dst, keep):
    """The base tokenizer with only the kept pieces, renumbered 0..n-1 in the same order."""
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    new_id = {int(old): new for new, old in enumerate(keep)}
    t["model"]["vocab"] = [t["model"]["vocab"][int(old)] for old in keep]
    t["model"]["unk_id"] = new_id[t["model"]["unk_id"]]
    for added in t["added_tokens"]:
        added["id"] = new_id[added["id"]]
    pp = t.get("post_processor") or {}
    for spec in (pp.get("special_tokens") or {}).values():
        spec["ids"] = [new_id[i] for i in spec["ids"]]
    Path(dst).write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")


def to_fp16_with_casts(src, dst):
    """Store large float weights as fp16; cast each to fp32 right before its first use."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(str(src))
    g = m.graph
    big = {i.name for i in g.initializer if i.data_type == TensorProto.FLOAT and np.prod(i.dims) >= 4096}
    halves = []
    for init in list(g.initializer):
        if init.name in big:
            g.initializer.remove(init)
            halves.append(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16"))
    g.initializer.extend(halves)
    nodes, done = list(g.node), set()
    del g.node[:]
    for node in nodes:
        for name in node.input:
            if name in big and name not in done:
                g.node.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT,
                                               name="cast_" + name))
                done.add(name)
        g.node.append(node)
    onnx.save_model(m, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=dst.name + ".data", size_threshold=1024)
    return len(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-from", choices=["train", "all"], default="all")
    ap.add_argument("--top", type=int, default=10000)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--eval-limit", type=int, help="score only the first N test tweets")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from lassa_infer.torch_model import RelevanceAndEntities

    tok = AutoTokenizer.from_pretrained(SRC)
    meta = json.loads((SRC / "labels.json").read_text())
    splits = ["train"] if args.vocab_from == "train" else ["train", "val", "test"]
    keep = kept_ids(tok, splits, args.top)
    # Position ids in XLM-R are counted from the padding id, so specials must keep their ids
    assert list(keep[:4]) == [0, 1, 2, 3], keep[:4]
    print(f"vocabulary {len(tok):,} -> {len(keep):,} pieces")

    config = AutoConfig.from_pretrained(SRC)
    model = RelevanceAndEntities(config, len(meta["tags"]))
    state = torch.load(SRC / "weights_fp16.pt", map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in state.items() if ".pooler." not in k})
    emb = model.encoder.embeddings.word_embeddings
    small = torch.nn.Embedding(len(keep), emb.embedding_dim, padding_idx=emb.padding_idx)
    small.weight.data = emb.weight.data[torch.from_numpy(keep)].clone()
    model.encoder.embeddings.word_embeddings = small
    model.encoder.config.vocab_size = len(keep)
    model.eval()

    fp32 = out / "model_fp32.onnx"
    ids = torch.tensor([[0, 100, 200, 2]])
    torch.onnx.export(model, (ids, torch.ones_like(ids)), str(fp32), input_names=["input_ids", "attention_mask"],
                      output_names=["relevance", "entities"], opset_version=17,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "relevance": {0: "batch"}, "entities": {0: "batch", 1: "seq"}})
    for old in (out / "model.onnx", out / "model.onnx.data"):
        old.unlink(missing_ok=True)
    n = to_fp16_with_casts(fp32, out / "model.onnx")
    fp32.unlink()
    write_tokenizer(SRC / "tokenizer.json", out / "tokenizer.json", keep)
    (out / "labels.json").write_text(json.dumps({**meta, "weights": "fp16", "vocab_size": int(len(keep)),
                                                  "vocab_from": args.vocab_from, "top": args.top}))
    size = sum(p.stat().st_size for p in out.glob("model.onnx*")) / 2**20
    print(f"saved {out.relative_to(ROOT)} ({size:.0f} MB, {n} weights in fp16)")

    # Score the shrunken model the way the API runs it
    from lassa_infer.model import InferenceService
    service = InferenceService(out)
    test = load("test")[:args.eval_limit]
    res = service.predict_batch([r["text_raw"] for r in test])
    prob = np.array([r["score"] for r in res])
    spans = [[[e["start"], e["end"], e["label"]] for e in r["entities"]] for r in res]
    report = {"vocab_from": args.vocab_from, "top": args.top, "vocab_size": int(len(keep)), "size_mb": round(size, 1),
              "test_tweets": len(test),
              "test": {"relevance": relevance_metrics(np.array([r["relevant"] for r in test]), prob),
                       "entities": span_prf([r["entities"] for r in test], spans),
                       "location_accuracy_on_relevant": location_accuracy(test, spans)}}
    path = ROOT / "reports" / f"onnx_metrics_{args.vocab_from}.json"
    path.write_text(json.dumps(report, indent=2))
    full = json.loads((ROOT / "reports" / "transformer_metrics.json").read_text())["test"]
    t = report["test"]
    print(f"{'':22}{'full model':>12}{'shrunk':>10}   (shrunk on {len(test)} test tweets)")
    for name, a, b in [("relevance F1", full["relevance"]["f1"], t["relevance"]["f1"]),
                       ("relevance accuracy", full["relevance"]["accuracy"], t["relevance"]["accuracy"]),
                       ("ROC AUC", full["relevance"]["roc_auc"], t["relevance"]["roc_auc"]),
                       *[(f"entity F1 {lab}", full["entities"][lab]["f1"], t["entities"][lab]["f1"])
                         for lab in ("LOC", "ORG", "FAC", "ALL")],
                       ("location accuracy", full["location_accuracy_on_relevant"], t["location_accuracy_on_relevant"])]:
        print(f"{name:22}{a:12.3f}{b:10.3f}")
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
