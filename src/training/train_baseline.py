#!/usr/bin/env python3
"""Retrain and evaluate the TF-IDF baseline on the new labels.

Relevance: TF-IDF + classic classifiers, using the API's own preprocessing
(legacy/tfidf/inference.py:preprocess_text) on the tweet as posted. The vectorizer is
fitted on the training split only. Models are compared on the validation split; the
chosen one is then scored once on the test split (the 2,000-tweet sample).

Locations: the API's current extractor (spaCy en_core_web_sm, first GPE/LOC, falling
back to a list of Nigerian states) and spaCy's full NER, scored against the gold spans.
These are the numbers the transformer model has to beat.

Input:  data/processed/training/{train,val,test}.jsonl (prepare_training_data.py)
Output: models/baseline/{tfidf_vectorizer,final_model}.joblib (gitignored)
        reports/baseline_metrics.json

Usage:
    python src/training/train_baseline.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "legacy" / "tfidf"))
from inference import naive_location_extract, preprocess_text  # noqa: E402

DATA = ROOT / "data" / "processed" / "training"
MODELS = ROOT / "models" / "baseline"
REPORT = ROOT / "reports" / "baseline_metrics.json"
DEPLOYED = ROOT / "legacy" / "tfidf"  # the model the API served before the transformer
SEED = 42

VECTORIZERS = {
    # The settings in notebooks/training.ipynb (the deployed model)
    "tfidf_original": dict(max_features=5000, min_df=5, max_df=0.8),
    # Word pairs keep phrases like "new cases", "not lassa"; sublinear tf damps repeats
    "tfidf_bigram": dict(ngram_range=(1, 2), min_df=2, max_df=0.8, max_features=50000, sublinear_tf=True),
}
CLASSIFIERS = {
    "naive_bayes": lambda: MultinomialNB(),
    "logistic_regression": lambda: LogisticRegression(C=4, max_iter=2000, class_weight="balanced"),
    "linear_svm": lambda: LinearSVC(C=0.5, class_weight="balanced"),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    n_jobs=-1, random_state=SEED),
}


def load(split):
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index(1)]
    return model.decision_function(X)


def relevance_metrics(y, pred, score):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1,
            "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def span_prf(gold, pred, labels=("LOC", "ORG", "FAC")):
    """Exact-match span precision / recall / F1, per label and overall."""
    out = {}
    for lab in (*labels, "ALL"):
        keep = (lambda s: True) if lab == "ALL" else (lambda s, lab=lab: s[2] == lab)
        tp = fp = fn = 0
        for g, p in zip(gold, pred):
            gs = {tuple(s) for s in g if keep(s)}
            ps = {tuple(s) for s in p if keep(s)}
            tp += len(gs & ps)
            fp += len(ps - gs)
            fn += len(gs - ps)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[lab] = {"precision": prec, "recall": rec,
                    "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "support": tp + fn}
    return out


def location_accuracy(rows, predicted):
    """For tweets labelled relevant: is the single location the API returns one of the gold places?

    Correct when it names a gold LOC (case-insensitive), or returns nothing and there is none.
    """
    hit = n = 0
    for row, loc in zip(rows, predicted):
        if not row["relevant"]:
            continue
        gold = {row["text"][s:e].lower() for s, e, lab in row["entities"] if lab == "LOC"}
        n += 1
        hit += (loc is None and not gold) or (loc is not None and loc.lower() in gold)
    return hit / n


def main():
    train, val, test = load("train"), load("val"), load("test")
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,}")
    t0 = time.time()
    clean = {name: [preprocess_text(r["text_raw"]) for r in rows]
             for name, rows in (("train", train), ("val", val), ("test", test))}
    y = {name: np.array([r["relevant"] for r in rows])
         for name, rows in (("train", train), ("val", val), ("test", test))}
    print(f"preprocessed in {time.time() - t0:.0f}s")

    report = {"relevance": {"validation": {}}, "locations": {}}

    # 1. The model deployed today, scored on the new test set as is
    try:
        vec = joblib.load(DEPLOYED / "tfidf_vectorizer.joblib")
        clf = joblib.load(DEPLOYED / "final_model.joblib")
        Xt = vec.transform(clean["test"])
        report["relevance"]["deployed_model_on_test"] = relevance_metrics(y["test"], clf.predict(Xt), scores(clf, Xt))
    except Exception as e:  # different scikit-learn version, missing file
        report["relevance"]["deployed_model_on_test"] = {"error": str(e)}

    # 2. Retrain every vectorizer x classifier, compare on validation
    fitted = {}
    for vname, vparams in VECTORIZERS.items():
        vec = TfidfVectorizer(**vparams).fit(clean["train"])
        Xtr, Xva = vec.transform(clean["train"]), vec.transform(clean["val"])
        for cname, make in CLASSIFIERS.items():
            clf = make().fit(Xtr, y["train"])
            m = relevance_metrics(y["val"], clf.predict(Xva), scores(clf, Xva))
            key = f"{vname}+{cname}"
            report["relevance"]["validation"][key] = m
            fitted[key] = (vec, clf)
            print(f"val  {key:38} acc {m['accuracy']:.3f}  F1 {m['f1']:.3f}  ROC AUC {m['roc_auc']:.3f}")

    best = max(report["relevance"]["validation"], key=lambda k: report["relevance"]["validation"][k]["f1"])
    vec, clf = fitted[best]
    Xte = vec.transform(clean["test"])
    report["relevance"]["chosen"] = best
    report["relevance"]["chosen_on_test"] = relevance_metrics(y["test"], clf.predict(Xte), scores(clf, Xte))
    # Same recipe as the deployed model, retrained on the new data, for a like-for-like comparison
    ovec, oclf = fitted["tfidf_original+random_forest"]
    Xo = ovec.transform(clean["test"])
    report["relevance"]["original_recipe_retrained_on_test"] = relevance_metrics(y["test"], oclf.predict(Xo), scores(oclf, Xo))

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, MODELS / "tfidf_vectorizer.joblib")
    joblib.dump(clf, MODELS / "final_model.joblib")

    # 3. Locations and entities on the test set
    import spacy
    nlp = spacy.load("en_core_web_sm")
    to_label = {"GPE": "LOC", "LOC": "LOC", "ORG": "ORG", "FAC": "FAC"}
    docs = list(nlp.pipe([r["text"] for r in test], batch_size=64))
    pred_spans = [[[e.start_char, e.end_char, to_label[e.label_]] for e in d.ents if e.label_ in to_label]
                  for d in docs]
    report["locations"]["spacy_ner_spans"] = span_prf([r["entities"] for r in test], pred_spans)

    # What the API returns today: first spaCy GPE/LOC, else the first Nigerian state named
    api_loc = []
    for r, d in zip(test, docs):
        loc = next((e.text.strip() for e in d.ents if e.label_ in {"GPE", "LOC"} and len(e.text) >= 2), None)
        api_loc.append(loc or naive_location_extract(r["text"]))
    report["locations"]["api_location_accuracy_on_relevant"] = location_accuracy(test, api_loc)
    report["locations"]["state_list_only_accuracy_on_relevant"] = location_accuracy(
        test, [naive_location_extract(r["text"]) for r in test])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))

    def line(name, m):
        if "error" in m:
            return f"{name:44} could not load: {m['error'][:80]}"
        return (f"{name:44} acc {m['accuracy']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  "
                f"F1 {m['f1']:.3f}  ROC AUC {m['roc_auc']:.3f}")

    print("\nTest set (2,000-tweet sample)")
    print(line("deployed model (old data)", report["relevance"]["deployed_model_on_test"]))
    print(line("original recipe, retrained", report["relevance"]["original_recipe_retrained_on_test"]))
    print(line(f"chosen: {best}", report["relevance"]["chosen_on_test"]))
    for lab, m in report["locations"]["spacy_ner_spans"].items():
        print(f"spaCy NER {lab:4} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  (n={m['support']})")
    print(f"API location correct on relevant tweets: {report['locations']['api_location_accuracy_on_relevant']:.1%}")
    print(f"State list alone:                        {report['locations']['state_list_only_accuracy_on_relevant']:.1%}")
    print(f"Saved {MODELS.relative_to(ROOT)} and {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
