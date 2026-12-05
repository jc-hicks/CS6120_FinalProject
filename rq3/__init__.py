"""RQ3: do Indonesian substitutes repair sentiment flips more than English ones?"""

# Five languages spanning closeness to Indonesian, closest first.
LANGUAGES = ("minangkabau", "balinese", "ngaju", "toba_batak", "buginese")


def results_dir(model: str | None = None):
    """Where RQ3's results for a model go: results/rq3 for the main model,
    results/rq3/<model> for the others (neighbor.translation.MODELS)."""
    from pathlib import Path

    from neighbor.translation import DEFAULT_MODEL

    base = Path("results/rq3")
    return base if model in (None, DEFAULT_MODEL) else base / model
