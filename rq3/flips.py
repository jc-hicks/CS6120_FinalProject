"""RQ3's flip definitions.

    from rq3.flips import PRIMARY, ROBUSTNESS, flipped
    flipped(gold, reference_label, translation_label)                # True, False or None
    flipped(gold, reference_label, translation_label, ROBUSTNESS)    # True or False

The classifier (neighbor.sentiment) is right on 86% of NusaX's human English
references, so a flip must not be confused with the classifier misreading a
sentence that any translation would carry.

- PRIMARY, reference-conditioned: a sentence counts only if the classifier
  labels its human reference correctly, and it flips when the translation's
  label differs from gold. Errors are measured against gold, on the sentences
  where the classifier is known to read the content right.
- ROBUSTNESS, against the reference's label: every sentence counts, and it
  flips when the translation's label differs from the reference's. It keeps
  the sentences the primary definition drops, measuring how far the
  translation moves from what the classifier reads in the human translation.

Both agree wherever the classifier is right on the reference. Flips are not
counted against gold on every sentence: where the classifier misreads the
reference, a translation that loses the sentiment word can match gold by
accident, and a substitution that restores the word would then count as
causing a flip, penalizing whichever substitution works better.
"""

from __future__ import annotations

PRIMARY = "reference-conditioned"
ROBUSTNESS = "reference-label"


def flipped(gold: str, reference: str, translation: str, definition: str = PRIMARY) -> bool | None:
    """Whether a translation's label is a flip; None if the sentence does not count.

    Args:
        gold: NusaX's label.
        reference: the classifier's label for the human English reference.
        translation: the classifier's label for the model's translation.
        definition: PRIMARY or ROBUSTNESS.
    """
    if definition == PRIMARY:
        return None if reference != gold else translation != gold
    if definition == ROBUSTNESS:
        return translation != reference
    raise ValueError(f"Unknown definition {definition!r}; expected {PRIMARY!r} or {ROBUSTNESS!r}")
