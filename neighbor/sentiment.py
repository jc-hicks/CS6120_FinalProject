"""RQ3's sentiment classifier, an off-the-shelf English three-class model.

    from neighbor.sentiment import SentimentClassifier
    classifier = SentimentClassifier()
    classifier.predict(["The food was great"])   # ["positive"]

The model is cardiffnlp/twitter-roberta-base-sentiment-latest (Loureiro et al.,
2022), pinned to one commit so results are reproducible. Its labels are
negative, neutral and positive, the same as NusaX's.

It is English-only on purpose. RQ3 classifies the LLM's English translations,
and a word the LLM leaves untranslated (such as an Indonesian substitute,
*kecewa*) should not count as translated sentiment. A multilingual classifier
would read it anyway and credit the Indonesian condition for a translation that
never happened. The model never saw NusaX, so it can be scored on every split
and cannot have learned NusaX's topic cues (brand names, places) the way a
classifier trained on NusaX does. The model card's preprocessing, which masks
@mentions and links, is skipped because NusaX's English sentences have neither.

Needs ``pip install torch transformers``. They are imported only when a
classifier is built, so the rest of the package keeps to the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
LABELS = ("negative", "neutral", "positive")


class SentimentClassifier:
    """Labels English sentences as negative, neutral or positive."""

    def __init__(self, device: str | None = None, batch_size: int = 32):
        """Load the pinned model.

        Args:
            device: "cuda", "mps" or "cpu". None picks the first available.
            batch_size: Sentences per forward pass.
        """
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION
        ).to(self.device).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(len(LABELS))]
        if set(self.labels) != set(LABELS):
            raise ValueError(f"Unexpected model labels {self.labels}; expected {LABELS}")

    def probabilities(self, texts: Sequence[str]) -> list[dict[str, float]]:
        """Return each sentence's probability for every label."""
        result = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                list(texts[start:start + self.batch_size]),
                padding=True, truncation=True, max_length=512, return_tensors="pt",
            ).to(self.device)
            with self._torch.no_grad():
                probs = self.model(**batch).logits.softmax(dim=-1).cpu().tolist()
            result.extend(dict(zip(self.labels, row)) for row in probs)
        return result

    def predict(self, texts: Sequence[str]) -> list[str]:
        """Return each sentence's most probable label."""
        return [max(p, key=p.get) for p in self.probabilities(texts)]


@dataclass(frozen=True)
class Scores:
    accuracy: float
    macro_f1: float
    # Per gold label: precision, recall, f1 and support (number of gold sentences).
    per_label: Mapping[str, Mapping[str, float]]
    # confusion[gold][predicted] counts sentences.
    confusion: Mapping[str, Mapping[str, int]]


def scores(gold: Sequence[str], predicted: Sequence[str], labels: Sequence[str] = LABELS) -> Scores:
    """Accuracy, per-label precision, recall and F1, and macro F1.

    Matches scikit-learn's classification_report, so the numbers compare
    directly with the bag-of-words baseline in eda_rq3.ipynb.
    """
    if len(gold) != len(predicted):
        raise ValueError(f"{len(gold)} gold labels but {len(predicted)} predictions")
    confusion = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, predicted):
        confusion[g][p] += 1

    per_label = {}
    for label in labels:
        correct = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_n = sum(confusion[g][label] for g in labels)
        precision = correct / predicted_n if predicted_n else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}

    accuracy = sum(confusion[label][label] for label in labels) / len(gold) if gold else 0.0
    macro_f1 = sum(per_label[label]["f1"] for label in labels) / len(labels)
    return Scores(accuracy, macro_f1, per_label, confusion)
