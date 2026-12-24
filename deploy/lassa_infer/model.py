"""Load the fine-tuned transformer and run it on raw tweets.

The model (trained by src/training/train_transformer.py) is one XLM-R encoder with a
relevance head and a BIO entity head. This file rebuilds that network from the saved
config, so no internet access is needed at run time. Long tweets are split into the same
overlapping windows used in training.

Model files (MODEL_DIR, default ./model):
    config.json, tokenizer.json, tokenizer_config.json, labels.json, weights_fp16.pt
If MODEL_DIR has no weights and HF_MODEL_REPO is set, they are downloaded from the
Hugging Face Hub first (HF_TOKEN for a private repo).
"""
import json
import os
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .places import state_of
from .text import model_text

THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.5"))


class RelevanceAndEntities(nn.Module):
    """Same layout as in train_transformer.py, so the saved state dict loads as is."""

    def __init__(self, config, n_tags):
        super().__init__()
        self.encoder = AutoModel.from_config(config, add_pooling_layer=False)
        h = config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.relevance = nn.Linear(h, 2)
        self.entities = nn.Linear(h, n_tags)

    def forward(self, ids, am):
        x = self.encoder(input_ids=ids, attention_mask=am).last_hidden_state
        return self.relevance(x[:, 0]), self.entities(x)


def _fetch(model_dir: Path):
    repo = os.getenv("HF_MODEL_REPO")
    if (model_dir / "weights_fp16.pt").exists() or not repo:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo, local_dir=model_dir, token=os.getenv("HF_TOKEN"))


class InferenceService:
    def __init__(self, model_dir=None):
        model_dir = Path(model_dir or os.getenv("MODEL_DIR", "model"))
        _fetch(model_dir)
        meta = json.loads((model_dir / "labels.json").read_text())
        self.tags, self.max_len, self.stride = meta["tags"], meta["max_len"], meta["stride"]
        self.base_model = meta["base_model"]
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        config = AutoConfig.from_pretrained(model_dir)
        self.model = RelevanceAndEntities(config, len(self.tags))
        state = torch.load(model_dir / "weights_fp16.pt", map_location="cpu")
        # The training run saved the encoder with its pooling layer; the heads do not use it
        state = {k: v.float() for k, v in state.items() if ".pooler." not in k}
        self.model.load_state_dict(state)
        self.model.eval()
        torch.set_num_threads(int(os.getenv("TORCH_THREADS", os.cpu_count() or 1)))

    @torch.no_grad()
    def predict_batch(self, tweets, batch_size=16):
        texts = [model_text(t) for t in tweets]
        enc = self.tok(texts, truncation=True, max_length=self.max_len, stride=self.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True)
        windows = list(zip(enc["input_ids"], enc["offset_mapping"], enc["overflow_to_sample_mapping"]))
        prob = [None] * len(texts)
        best = [dict() for _ in texts]   # per tweet: token offsets -> (margin from window edge, tag)
        for i in range(0, len(windows), batch_size):
            chunk = windows[i:i + batch_size]
            n = max(len(ids) for ids, _, _ in chunk)
            ids = torch.full((len(chunk), n), self.tok.pad_token_id)
            am = torch.zeros((len(chunk), n), dtype=torch.long)
            for j, (w, _, _) in enumerate(chunk):
                ids[j, :len(w)] = torch.tensor(w)
                am[j, :len(w)] = 1
            rel, ent = self.model(ids, am)
            p = torch.softmax(rel, -1)[:, 1].tolist()
            for (w, offsets, s), pw, tags in zip(chunk, p, ent.argmax(-1).tolist()):
                if prob[s] is None:
                    prob[s] = pw
                real = [k for k, (a, b) in enumerate(offsets) if a != b]
                if not real:
                    continue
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
        prob = 0.0 if prob is None else prob      # empty text after cleaning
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
