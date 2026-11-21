"""Validate RQ3's sentiment classifier on NusaX's human English references.

Run from the repo root: python3 -m rq3.validate_classifier

Scores the classifier against the gold labels on the test split, which compares
with the bag-of-words baseline in eda_rq3.ipynb, and on all splits, which RQ3
classifies since it is inference only. Writes results/rq3/:

- reference_predictions.csv: the label and probabilities for every English
  reference, so later steps can compare each translation with its reference.
- classifier_scores.csv: precision, recall, F1 and support per label, with
  accuracy and macro F1, for each subset.
"""

from __future__ import annotations

import csv
from pathlib import Path

from neighbor.data import load_sentences
from neighbor.sentiment import LABELS, MODEL, REVISION, SentimentClassifier, scores

OUT = Path("results/rq3")


def main() -> None:
    rows = load_sentences(languages=("english",))
    classifier = SentimentClassifier()
    probs = classifier.probabilities([r.text["english"] for r in rows])
    predicted = [max(p, key=p.get) for p in probs]

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "reference_predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "gold", "predicted", *(f"p_{label}" for label in LABELS)])
        for r, label, p in zip(rows, predicted, probs):
            writer.writerow([r.id, r.split, r.label, label, *(f"{p[l]:.4f}" for l in LABELS)])

    subsets = {
        "test": [i for i, r in enumerate(rows) if r.split == "test"],
        "all splits": list(range(len(rows))),
    }
    print(f"{MODEL} @ {REVISION[:7]} on {classifier.device}\n")
    with open(OUT / "classifier_scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subset", "row", "precision", "recall", "f1", "support"])
        for subset, index in subsets.items():
            s = scores([rows[i].label for i in index], [predicted[i] for i in index])
            for label in LABELS:
                m = s.per_label[label]
                writer.writerow([subset, label, *(f"{m[k]:.3f}" for k in ("precision", "recall", "f1")), m["support"]])
            writer.writerow([subset, "accuracy", "", "", f"{s.accuracy:.3f}", len(index)])
            writer.writerow([subset, "macro avg", "", "", f"{s.macro_f1:.3f}", len(index)])
            print_report(subset, s, len(index))


def print_report(subset: str, s, n: int) -> None:
    print(f"{subset} (n={n}): accuracy {s.accuracy:.3f}, macro F1 {s.macro_f1:.3f}")
    print(f"{'':>10} {'precision':>9} {'recall':>7} {'f1':>6} {'support':>7}")
    for label in LABELS:
        m = s.per_label[label]
        print(f"{label:>10} {m['precision']:>9.3f} {m['recall']:>7.3f} {m['f1']:>6.3f} {m['support']:>7}")
    print("confusion (rows gold, columns predicted):")
    print(f"{'':>10} " + " ".join(f"{label:>9}" for label in LABELS))
    for gold in LABELS:
        print(f"{gold:>10} " + " ".join(f"{s.confusion[gold][p]:>9}" for p in LABELS))
    print()


if __name__ == "__main__":
    main()
