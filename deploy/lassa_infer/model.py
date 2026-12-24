"""Run the Lassa fever model on raw tweets.

The model (trained by src/training/train_transformer.py, shrunk and exported by
src/training/export_onnx.py) is one XLM-R encoder with a relevance head and a BIO entity
head, stored as int8 ONNX. It runs on onnxruntime with the `tokenizers` library, so the
API needs neither PyTorch nor transformers and fits in 512 MB. Long tweets are split
into the same overlapping windows used in training.

Model files (MODEL_DIR, default ./model):
    model.onnx, model.onnx.data (the weights), tokenizer.json, labels.json
If MODEL_DIR has no model.onnx and HF_MODEL_REPO is set, the files are downloaded from
the Hugging Face Hub first (HF_TOKEN for a private repo).
"""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .places import state_of
from .text import model_text

THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.5"))
FILES = ["model.onnx", "model.onnx.data", "tokenizer.json", "labels.json"]


def _fetch(model_dir: Path):
    repo = os.getenv("HF_MODEL_REPO")
    if (model_dir / "model.onnx").exists() or not repo:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo, local_dir=model_dir, token=os.getenv("HF_TOKEN"), allow_patterns=FILES)


class InferenceService:
    def __init__(self, model_dir=None):
        model_dir = Path(model_dir or os.getenv("MODEL_DIR", "model"))
        _fetch(model_dir)
        meta = json.loads((model_dir / "labels.json").read_text())
        self.tags, self.max_len, self.stride = meta["tags"], meta["max_len"], meta["stride"]
        self.base_model = meta["base_model"]
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=self.max_len, stride=self.stride)
        self.pad_id = self.tok.token_to_id("<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "0"))  # 0 = all cores
        opts.enable_mem_pattern = False   # lower peak memory with varying lengths
        if meta.get("weights") == "fp16":
            # Weights are stored in fp16 and cast to fp32 per layer as it runs. Constant
            # folding would cast them all up front and double the memory, so it is off.
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            opts.execution_order = ort.ExecutionOrder.PRIORITY_BASED   # cast each weight when it is needed
            opts.enable_cpu_mem_arena = False   # give each cast-up weight back once it has been used
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), opts,
                                            providers=["CPUExecutionProvider"])

    def _windows(self, texts):
        """(token ids, offsets, tweet index) per window, like the training tokenizer."""
        out = []
        for i, enc in enumerate(self.tok.encode_batch(texts)):
            for e in [enc] + list(enc.overflowing):
                out.append((e.ids, e.offsets, i))
        return out

    def predict_batch(self, tweets, batch_size=int(os.getenv("BATCH_SIZE", "4"))):
        texts = [model_text(t) for t in tweets]
        windows = self._windows(texts)
        prob = [None] * len(texts)
        best = [dict() for _ in texts]   # per tweet: token offsets -> (margin from window edge, tag)
        for i in range(0, len(windows), batch_size):
            chunk = windows[i:i + batch_size]
            n = max(len(ids) for ids, _, _ in chunk)
            ids = np.full((len(chunk), n), self.pad_id, dtype=np.int64)
            am = np.zeros((len(chunk), n), dtype=np.int64)
            for j, (w, _, _) in enumerate(chunk):
                ids[j, :len(w)] = w
                am[j, :len(w)] = 1
            rel, ent = self.session.run(None, {"input_ids": ids, "attention_mask": am})
            rel = np.exp(rel - rel.max(-1, keepdims=True))
            p = (rel[:, 1] / rel.sum(-1)).tolist()
            for (w, offsets, s), pw, tags in zip(chunk, p, ent.argmax(-1).tolist()):
                if prob[s] is None:
                    prob[s] = pw
                real = [k for k, (a, b) in enumerate(offsets) if a != b]
                for k in real:
                    margin = min(k - real[0], real[-1] - k)
                    key = tuple(offsets[k])
                    if key not in best[s] or margin > best[s][key][0]:
                        best[s][key] = (margin, tags[k])
        return [self._result(t, p, b) for t, p, b in zip(texts, prob, best)]

    def predict(self, tweet):
        return self.predict_batch([tweet])[0]

    def _spans(self, text, best):
        spans, cur = [], None
        for (s, e) in sorted(best):
            tag = self.tags[best[(s, e)][1]]
            if tag == "O":
                cur = None
                continue
            pre, lab = tag.split("-")
            if pre == "I" and cur is not None and cur[2] == lab:
                cur[1] = e
            else:
                cur = [s, e, lab]
                spans.append(cur)
        out = []
        for s, e, lab in spans:
            while s < e and text[s].isspace():
                s += 1
            out.append((s, e, lab))
        return out

    def _result(self, text, prob, best):
        prob = 0.0 if prob is None else float(prob)   # empty text after cleaning
        entities = [{"text": text[s:e], "label": lab, "start": s, "end": e,
                     "state": state_of(text[s:e]) if lab in ("LOC", "FAC") else None}
                    for s, e, lab in self._spans(text, best)]
        relevant = prob >= THRESHOLD
        states = []
        for ent in entities:
            if ent["state"] and ent["state"] not in states:
                states.append(ent["state"])
        places = [ent for ent in entities if ent["label"] == "LOC"]
        # The reported location: the first place that is in Nigeria, else the first place
        loc = next((p["text"] for p in places if p["state"]), places[0]["text"] if places else None)
        return {
            "is_relevant": relevant,
            "score": round(prob, 4),
            "location": loc if relevant else None,
            "state": states[0] if relevant and states else None,
            "states": states if relevant else [],
            "entities": entities,
            "text": text,
        }
