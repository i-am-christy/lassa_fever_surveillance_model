"""Figures for the model-building report, drawn from the saved results.

    python src/reporting/make_figures.py

Reads reports/*.json, reports/transformer_test_predictions.jsonl and the data splits.
ROC and precision-recall curves for the TF-IDF models also need models/baseline/ (from
train_baseline.py) and legacy/tfidf/; without them those curves show the transformer only.
Writes reports/figures/*.png (300 dpi).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT = REPORTS / "figures"
DATA = ROOT / "data" / "processed" / "training"

# Colors: one per entity, kept the same across figures
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, LIGHT = "#a3a3a3", "#e6e6e6"
INK, INK2 = "#191919", "#666666"
MODEL_COLOR = {"Previous model": GRAY, "TF-IDF + RF (retrained)": AQUA,
               "TF-IDF + SVM (best)": ORANGE, "AfroXLMR": BLUE}
ENT_COLOR = {"LOC": BLUE, "ORG": ORANGE, "FAC": AQUA}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#cfcfcf", "axes.labelcolor": INK2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300,
})


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save(fig, name, note=None):
    if note:
        fig.text(0.01, -0.02, note, fontsize=8, color=INK2, ha="left", va="top")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"reports/figures/{name}.png")


def bar_labels(ax, bars, fmt="{:.3f}", inside=False, size=8):
    for b in bars:
        v = b.get_height()
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=size, color=INK)


def grouped(ax, groups, series, values, colors, fmt="{:.3f}", width=0.8):
    """values[s][g]; a 2-point gap between bars."""
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, values[i], w * 0.92, color=colors[i], label=s, zorder=2)
        bar_labels(ax, bars, fmt, size=7 if n > 3 else 8)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- figures

def fig_pipeline():
    steps = [("Collect", "19,565 tweets\n(SocialData)"),
             ("Clean", "normalise text,\nflag near-copies"),
             ("Label", "relevance;\nplaces, orgs,\nfacilities"),
             ("Split", "train 15,331\nval 1,668\ntest 2,000"),
             ("Train", "TF-IDF baselines,\n3 transformers"),
             ("Evaluate", "held-out test set"),
             ("Shrink", "ONNX, fp16,\nsmaller vocab"),
             ("Deploy", "FastAPI on\nRender free")]
    fig, ax = plt.subplots(figsize=(13, 2.6))
    ax.set_axis_off(); ax.set_xlim(0, len(steps) * 1.5); ax.set_ylim(0, 2)
    for i, (title, body) in enumerate(steps):
        x = i * 1.5 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.2, 1.3, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#eef5fd" if i < 4 else "#fdf1ea", ec=BLUE if i < 4 else ORANGE, lw=1.2))
        ax.text(x + 0.6, 1.38, title, ha="center", va="center", fontsize=10.5, weight="bold")
        ax.text(x + 0.6, 0.85, body, ha="center", va="center", fontsize=7.4, color=INK2, linespacing=1.35)
        if i < len(steps) - 1:
            ax.annotate("", (x + 1.42, 1.0), (x + 1.22, 1.0),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.text(0.1, 1.9, "Data preparation", color=BLUE, fontsize=9, weight="bold")
    ax.text(6.1, 1.9, "Modelling and deployment", color=ORANGE, fontsize=9, weight="bold")
    save(fig, "01_pipeline")


def fig_dataset(stats, rows):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1.1, 1.6]})
    splits = ["train", "val", "test"]
    rel = [stats[s]["relevant"] for s in splits]
    irr = [stats[s]["tweets"] - stats[s]["relevant"] for s in splits]
    x = np.arange(3)
    a.bar(x, irr, 0.6, color=GRAY, label="Not relevant", zorder=2)
    a.bar(x, rel, 0.6, bottom=np.array(irr) + 0, color=BLUE, label="Relevant", zorder=2,
          edgecolor="white", linewidth=1.5)
    for i in range(3):
        t = rel[i] + irr[i]
        a.text(i, t, f"{t:,}\n{rel[i] / t:.0%} relevant", ha="center", va="bottom", fontsize=8)
    a.set_xticks(x, ["Train", "Validation", "Test"]); a.grid(axis="x", visible=False)
    a.set_ylim(0, 18500); a.set_ylabel("Tweets"); a.set_title("Tweets per split")
    a.legend(loc="upper right", fontsize=8)

    ents = ["LOC", "ORG", "FAC"]
    totals = {e: sum(stats[s]["entities"][e] for s in splits) for e in ents}
    bars = b.bar(ents, [totals[e] for e in ents], 0.6, color=[ENT_COLOR[e] for e in ents], zorder=2)
    bar_labels(b, bars, "{:,.0f}")
    b.set_xticks(range(3), ["Places\n(LOC)", "Organisations\n(ORG)", "Health facilities\n(FAC)"])
    b.grid(axis="x", visible=False); b.set_ylabel("Labelled spans"); b.set_title("Labelled entity spans")

    years = Counter((r["year"], r["relevant"]) for r in rows)
    ys = sorted({y for y, _ in years})
    r1 = [years[(y, 1)] for y in ys]; r0 = [years[(y, 0)] for y in ys]
    c.bar(ys, r0, 0.7, color=GRAY, label="Not relevant", zorder=2)
    c.bar(ys, r1, 0.7, bottom=r0, color=BLUE, label="Relevant", zorder=2, edgecolor="white", linewidth=1.5)
    c.set_xticks(ys, [str(y) for y in ys], rotation=0, fontsize=8)
    c.grid(axis="x", visible=False); c.set_ylabel("Tweets"); c.set_title("Tweets per year (train, val and test)")
    c.set_ylim(0, 4200); c.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout(w_pad=3)
    save(fig, "02_dataset", f"{stats['excluded_near_copies_of_test']} near-copies of test tweets were left out of "
                            "training. Splits are grouped so copies never cross splits.")


def fig_baseline_sweep(base):
    val = base["relevance"]["validation"]
    names = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic regression",
             "linear_svm": "Linear SVM", "random_forest": "Random forest"}
    clfs = list(names)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vals = [[val[f"tfidf_{v}+{c}"]["f1"] for c in clfs] for v in ("original", "bigram")]
    grouped(ax, [names[c] for c in clfs], ["TF-IDF, original settings", "TF-IDF, words + bigrams"],
            vals, [AQUA, ORANGE])
    ax.set_ylim(0.8, 0.9); ax.set_ylabel("Relevance F1 (validation)")
    ax.set_title("Baseline search: 8 TF-IDF models on the validation set")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    save(fig, "03_baseline_sweep", "Chosen: words + bigrams with a linear SVM (highest validation F1). "
                                   "Y axis starts at 0.80.")


def fig_transformer_candidates(tm):
    labels = {"xlm-roberta-base": "XLM-R base", "Davlan/afro-xlmr-base": "AfroXLMR base",
              "cardiffnlp/twitter-xlm-roberta-base": "Twitter XLM-R"}
    colors = {"xlm-roberta-base": ORANGE, "Davlan/afro-xlmr-base": BLUE,
              "cardiffnlp/twitter-xlm-roberta-base": AQUA}
    models = list(labels)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in ((axes[0], "val_relevance_f1", "Relevance F1"),
                           (axes[1], "val_entity_f1", "Entity F1, all types"),
                           (axes[2], "train_loss", "Training loss")):
        for m in models:
            h = tm["models"][m]["history"]
            ep = [e["epoch"] for e in h]; v = [e[key] for e in h]
            ax.plot(ep, v, color=colors[m], lw=2, marker="o", ms=5, label=labels[m],
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            if m == "Davlan/afro-xlmr-base" and key != "train_loss":
                ax.annotate(f"{v[-1]:.3f}", (ep[-1], v[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8)
        ax.set_xticks(range(1, len(h) + 1)); ax.set_xlabel("Epoch")
        ax.set_title(title + (" (validation)" if key != "train_loss" else ""))
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(w_pad=3)
    save(fig, "04_transformer_training", "Three multilingual transformers fine-tuned for 5 epochs on a Kaggle T4 GPU. "
                                         "AfroXLMR scored best on validation and was kept.")

    fig, ax = plt.subplots(figsize=(7, 4))
    vals = [[tm["models"][m]["val"]["relevance"]["f1"], tm["models"][m]["val"]["entities"]["ALL"]["f1"],
             tm["models"][m]["val"]["location_accuracy_on_relevant"]] for m in models]
    grouped(ax, ["Relevance F1", "Entity F1", "Location accuracy"], [labels[m] for m in models], vals,
            [colors[m] for m in models])
    ax.set_ylim(0.85, 1.0); ax.set_title("Transformer candidates, validation set")
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    save(fig, "05_transformer_candidates", "Y axis starts at 0.85.")


def fig_relevance_comparison(base, tm):
    b = base["relevance"]
    models = {"Previous model": b["deployed_model_on_test"],
              "TF-IDF + RF (retrained)": b["original_recipe_retrained_on_test"],
              "TF-IDF + SVM (best)": b["chosen_on_test"], "AfroXLMR": tm["test"]["relevance"]}
    metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
               ("f1", "F1"), ("roc_auc", "ROC AUC")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    grouped(ax, [m[1] for m in metrics], list(models),
            [[models[k][m] for m, _ in metrics] for k in models], [MODEL_COLOR[k] for k in models])
    ax.set_ylim(0.5, 1.04); ax.set_ylabel("Score (test set, 2,000 tweets)")
    ax.set_title("Relevance: is the tweet about real Lassa fever activity?")
    ax.legend(fontsize=8, loc="upper left", ncol=4)
    save(fig, "06_relevance_comparison", "Previous model = the TF-IDF + random forest the API served before. "
                                         "Retrained = same recipe on the new labels. Y axis starts at 0.5.")


def fig_confusions(base, tm):
    items = [("Previous model", base["relevance"]["deployed_model_on_test"]["confusion"]),
             ("TF-IDF + SVM (best)", base["relevance"]["chosen_on_test"]["confusion"]),
             ("AfroXLMR", tm["test"]["relevance"]["confusion"])]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#84b9f3", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (name, c) in zip(axes, items):
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=1250)
        for i in range(2):
            for j in range(2):
                v = m[i, j]; share = v / m[i].sum()
                ax.text(j, i, f"{v:,}\n{share:.1%} of row", ha="center", va="center", fontsize=9,
                        color="white" if v > 600 else INK)
        ax.set_xticks([0, 1], ["Not relevant", "Relevant"]); ax.set_yticks([0, 1], ["Not relevant", "Relevant"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual" if ax is axes[0] else "")
        ax.grid(False); ax.set_title(name, fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Confusion matrices, test set (2,000 tweets: 1,201 not relevant, 799 relevant)",
                 x=0.01, ha="left", fontsize=12, weight="bold")
    fig.tight_layout(w_pad=2)
    save(fig, "07_confusion_matrices", "Off-diagonal cells are errors: false alarms (top right) "
                                       "and missed reports (bottom left).")


def baseline_scores(test):
    """Test-set scores of the TF-IDF models, if their files are present."""
    out = {}
    try:
        import joblib
        sys.path.insert(0, str(ROOT / "legacy" / "tfidf"))
        from inference import preprocess_text
        clean = [preprocess_text(r["text_raw"]) for r in test]
        for name, folder in (("Previous model", ROOT / "legacy" / "tfidf"),
                             ("TF-IDF + SVM (best)", ROOT / "models" / "baseline")):
            if not (folder / "final_model.joblib").exists():
                continue
            vec = joblib.load(folder / "tfidf_vectorizer.joblib"); clf = joblib.load(folder / "final_model.joblib")
            X = vec.transform(clean)
            out[name] = (clf.predict_proba(X)[:, list(clf.classes_).index(1)]
                         if hasattr(clf, "predict_proba") else clf.decision_function(X))
    except Exception as e:  # missing files, scikit-learn version mismatch
        print("TF-IDF curves skipped:", e)
    return out


def fig_curves(test, preds, tm):
    y = np.array([r["relevant"] for r in test])
    prob = {p["tweet_id"]: p["prob"] for p in preds}
    curves = baseline_scores(test)
    curves["AfroXLMR"] = np.array([prob[r["tweet_id"]] for r in test])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    exact = {"AfroXLMR": (tm["test"]["relevance"]["roc_auc"], tm["test"]["relevance"]["pr_auc"])}
    for name, s in curves.items():
        auc, ap = exact.get(name, (roc_auc_score(y, s), average_precision_score(y, s)))
        fpr, tpr, _ = roc_curve(y, s)
        a.plot(fpr, tpr, color=MODEL_COLOR[name], lw=2, label=f"{name}  (AUC {auc:.3f})")
        p, r, _ = precision_recall_curve(y, s)
        b.plot(r, p, color=MODEL_COLOR[name], lw=2, label=f"{name}  (AP {ap:.3f})")
    a.plot([0, 1], [0, 1], color=LIGHT, lw=1.2, ls="--", zorder=0)
    a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.set_title("ROC curve")
    b.axhline(y.mean(), color=LIGHT, lw=1.2, ls="--", zorder=0)
    b.set_xlabel("Recall"); b.set_ylabel("Precision"); b.set_title("Precision-recall curve")
    for ax in (a, b):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(fontsize=8, loc="lower right" if ax is a else "lower left")
    fig.tight_layout(w_pad=3)
    save(fig, "08_roc_pr_curves", "Test set. Dashed lines: random guessing. AfroXLMR curves are drawn from scores "
                                   "saved to 3 decimals; AUC and AP are from the exact scores.")


def fig_score_distribution(test, preds):
    prob = {p["tweet_id"]: p["prob"] for p in preds}
    s1 = [prob[r["tweet_id"]] for r in test if r["relevant"]]
    s0 = [prob[r["tweet_id"]] for r in test if not r["relevant"]]
    bins = np.linspace(0, 1, 21)
    h0, _ = np.histogram(s0, bins); h1, _ = np.histogram(s1, bins)
    mid = (bins[:-1] + bins[1:]) / 2; w = 0.021
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(mid - w / 2, h0, w * 0.9, color=GRAY, label=f"Not relevant (n={len(s0):,})", zorder=2)
    ax.bar(mid + w / 2, h1, w * 0.9, color=BLUE, label=f"Relevant (n={len(s1):,})", zorder=2)
    ax.axvline(0.5, color=INK, lw=1, ls="--", zorder=3)
    ax.set_yscale("log"); ax.set_ylim(0.7, 3000)
    ax.text(0.51, 1500, "threshold 0.5", fontsize=8, va="center")
    ax.set_xlim(0, 1); ax.set_xlabel("AfroXLMR relevance score (bins of 0.05)"); ax.set_ylabel("Tweets (log scale)")
    ax.set_title("Model scores by true label (test set)"); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.12, 1))
    ax.grid(axis="x", visible=False)
    save(fig, "09_score_distribution", "Most tweets score near 0 or 1. Errors: blue bars left of the line are missed reports "
                                       f"({sum(v < 0.5 for v in s1)}), grey bars right of it are false alarms "
                                       f"({sum(v >= 0.5 for v in s0)}).")


def fig_entities(base, tm):
    sp = base["locations"]["spacy_ner_spans"]; te = tm["test"]["entities"]
    types = ["LOC", "ORG", "FAC", "ALL"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.2]})
    grouped(a, ["Places\n(LOC)", "Organisations\n(ORG)", "Facilities\n(FAC)", "All"],
            ["spaCy (baseline)", "AfroXLMR"], [[sp[t]["f1"] for t in types], [te[t]["f1"] for t in types]],
            [GRAY, BLUE])
    a.set_ylim(0, 1.08); a.set_ylabel("F1, exact span match"); a.set_title("Entity recognition, test set")
    a.legend(fontsize=8, loc="upper right")
    grouped(b, [f"{n}\nn={te[t]['support']:,}" for n, t in zip(["Places (LOC)", "Organisations (ORG)", "Facilities (FAC)", "All"], types)],
            ["Precision", "Recall", "F1"],
            [[te[t][k] for t in types] for k in ("precision", "recall", "f1")], [AQUA, ORANGE, BLUE])
    b.set_ylim(0, 1.08); b.set_title("AfroXLMR entity scores by type")
    b.legend(fontsize=8, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.1))
    fig.tight_layout(w_pad=3)
    save(fig, "10_entity_scores", "n = labelled spans in the test set. A span counts only if its start, end and type "
                                  "all match the label.")


def fig_location(base, tm):
    items = [("State-name list only", base["locations"]["state_list_only_accuracy_on_relevant"], LIGHT),
             ("Previous API rule", base["locations"]["api_location_accuracy_on_relevant"], GRAY),
             ("AfroXLMR", tm["test"]["location_accuracy_on_relevant"], BLUE)]
    fig, ax = plt.subplots(figsize=(8, 3))
    y = np.arange(len(items))[::-1]
    for yi, (n, v, c) in zip(y, items):
        ax.barh(yi, v, 0.55, color=c, zorder=2, edgecolor="#bdbdbd" if c == LIGHT else c)
        ax.text(v + 0.01, yi, f"{v:.1%}", va="center", fontsize=9)
    ax.set_yticks(y, [i[0] for i in items]); ax.set_xlim(0, 1.08); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Location found correctly, relevant test tweets (n=799)")
    save(fig, "11_location_accuracy", "Correct = the reported location matches a labelled place in the tweet.")


def fig_shrink(tm, onnx):
    full = tm["test"]; small = onnx["test"]
    rows = [("Relevance F1", full["relevance"]["f1"], small["relevance"]["f1"]),
            ("Accuracy", full["relevance"]["accuracy"], small["relevance"]["accuracy"]),
            ("ROC AUC", full["relevance"]["roc_auc"], small["relevance"]["roc_auc"]),
            ("Entity F1", full["entities"]["ALL"]["f1"], small["entities"]["ALL"]["f1"]),
            ("Location acc.", full["location_accuracy_on_relevant"], small["location_accuracy_on_relevant"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.6, 1]})
    grouped(a, [r[0] for r in rows], ["Full model (PyTorch, 556 MB)", "Shrunk model (ONNX fp16, 204 MB)"],
            [[r[1] for r in rows], [r[2] for r in rows]], [BLUE, ORANGE])
    a.set_ylim(0.8, 1.0); a.set_title("Accuracy kept after shrinking (test set)", pad=26)
    a.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    x = np.arange(2)
    b1 = b.bar([-0.2], [556], 0.38, color=BLUE, zorder=2)
    b2 = b.bar([0.2, 1], [204, 398], 0.38, color=ORANGE, zorder=2)
    bar_labels(b, list(b1) + list(b2), "{:.0f} MB")
    b.axhline(512, color="#c0392b", lw=1.2, ls="--"); b.text(1.25, 520, "Render free limit 512 MB", fontsize=8,
                                                             color="#c0392b", ha="right", va="bottom")
    b.set_xticks(x, ["Model size", "Server memory\n(peak, shrunk)"]); b.grid(axis="x", visible=False)
    b.set_ylim(0, 640); b.set_ylabel("MB"); b.set_title("Size and memory", pad=26)
    fig.tight_layout(w_pad=3)
    save(fig, "12_shrunk_model", f"Shrunk model: vocabulary cut from 250,002 to {onnx['vocab_size']:,} word pieces "
                                 "(taken from training tweets only, for a fair test). Left Y axis starts at 0.80.")


def fig_summary(base, tm):
    b = base["relevance"]
    rows = [("Relevance accuracy", b["deployed_model_on_test"]["accuracy"], tm["test"]["relevance"]["accuracy"]),
            ("Relevance F1", b["deployed_model_on_test"]["f1"], tm["test"]["relevance"]["f1"]),
            ("Entity F1", base["locations"]["spacy_ner_spans"]["ALL"]["f1"], tm["test"]["entities"]["ALL"]["f1"]),
            ("Location accuracy", base["locations"]["api_location_accuracy_on_relevant"],
             tm["test"]["location_accuracy_on_relevant"])]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(rows))[::-1]
    for yi, (n, old, new) in zip(y, rows):
        ax.plot([old, new], [yi, yi], color=LIGHT, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter([old], [yi], s=70, color=GRAY, zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter([new], [yi], s=70, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(old - 0.012, yi, f"{old:.0%}" if "accuracy" in n else f"{old:.2f}", ha="right", va="center", fontsize=8.5)
        ax.text(new + 0.012, yi, f"{new:.0%}" if "accuracy" in n else f"{new:.2f}", ha="left", va="center",
                fontsize=8.5, weight="bold")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0.35, 1.05); ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=GRAY, s=50, label="Before (previous model, spaCy for entities)")
    ax.scatter([], [], color=BLUE, s=50, label="After (AfroXLMR)")
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("Before and after, test set", pad=28)
    save(fig, "00_summary_before_after")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = json.load(open(REPORTS / "baseline_metrics.json"))
    tm = json.load(open(REPORTS / "transformer_metrics.json"))
    onnx = json.load(open(REPORTS / "onnx_metrics_train.json"))
    stats = json.load(open(DATA / "split_stats.json"))
    test = load_jsonl(DATA / "test.jsonl")
    rows = load_jsonl(DATA / "train.jsonl") + load_jsonl(DATA / "val.jsonl") + test
    preds = load_jsonl(REPORTS / "transformer_test_predictions.jsonl")
    fig_summary(base, tm)
    fig_pipeline()
    fig_dataset(stats, rows)
    fig_baseline_sweep(base)
    fig_transformer_candidates(tm)
    fig_relevance_comparison(base, tm)
    fig_confusions(base, tm)
    fig_curves(test, preds, tm)
    fig_score_distribution(test, preds)
    fig_entities(base, tm)
    fig_location(base, tm)
    fig_shrink(tm, onnx)


if __name__ == "__main__":
    main()
