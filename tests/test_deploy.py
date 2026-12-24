"""Checks that the API sees tweets the way the model was trained, and gives the same answers.

    pytest tests/

The last test needs the model in deploy/model/ (or MODEL_DIR) and is skipped without it.
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

from lassa_infer.places import state_of  # noqa: E402
from lassa_infer.text import model_text  # noqa: E402

TEST = ROOT / "data" / "processed" / "training" / "test.jsonl"
PREDICTIONS = ROOT / "reports" / "transformer_test_predictions.jsonl"
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "deploy" / "model"))


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_text_cleaning_matches_training():
    """deploy/lassa_infer/text.py is a copy of the training cleaner; they must agree."""
    import clean_label_lassa as clean
    samples = ["RT @NCDCgov: #LassaFever cases in #OndoState rise &amp; 3 die 😢 https://t.co/x",
               "@user1 @user2 via @WHONigeria: Lassa in Edo...", "Lassa fever: FMC Owo… "]
    if TEST.exists():
        samples += [r["text_raw"] for r in load(TEST)]
    for raw in samples:
        assert model_text(raw) == clean.ner_text(clean.normalize_text(raw)), raw


@pytest.mark.parametrize("name,state", [
    ("Ondo State", "Ondo"), ("OndoState", "Ondo"), ("ONDO", "Ondo"), ("Owo", "Ondo"), ("FMC Owo", "Ondo"),
    ("Federal Medical Centre, Owo", "Ondo"), ("ISTH", "Edo"), ("Irrua", "Edo"), ("Benin City", "Edo"),
    ("Etsako West LGA", "Edo"), ("Abuja", "FCT"), ("C/River", "Cross River"), ("Lassa", "Borno"),
    ("Benin", None), ("Niger Delta", None), ("Nigeria", None), ("Liberia", None), ("Iowa", None),
    ("Lassa fever isolation centre", None),
])
def test_state_of(name, state):
    assert state_of(name) == state


@pytest.mark.skipif(not (MODEL_DIR / "weights_fp16.pt").exists() or not TEST.exists(),
                    reason="model weights or test split not present")
def test_api_matches_training_run():
    """Running the API code on the raw test tweets reproduces the predictions made on Kaggle."""
    from lassa_infer.model import InferenceService
    service = InferenceService(MODEL_DIR)
    rows = load(TEST)[:300]
    expected = {p["tweet_id"]: p for p in load(PREDICTIONS)}
    out = service.predict_batch([r["text_raw"] for r in rows])
    same_label = same_spans = 0
    for r, o in zip(rows, out):
        e = expected[r["tweet_id"]]
        assert o["text"] == r["text"]
        assert abs(o["score"] - e["prob"]) < 0.02          # fp16 weights on GPU vs fp32 on CPU
        same_label += o["is_relevant"] == (e["prob"] >= 0.5)
        same_spans += [[x["start"], x["end"], x["label"]] for x in o["entities"]] == e["pred"]
    assert same_label / len(rows) >= 0.99
    assert same_spans / len(rows) >= 0.98
