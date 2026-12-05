"""Translate RQ3's three versions of every clean sentence into English.

Run from the repo root on a GPU (rq3_translate_colab.ipynb does this on Colab):

    python3 -m rq3.translate --pilot 20    # the first 20 sentences per language
    python3 -m rq3.translate               # all 852 sentences x 3 versions
    python3 -m rq3.translate --all-sentences
    python3 -m rq3.translate --model qwen3-4b   # the second model

Reads results/rq3/variants.csv and writes one row per sentence, language and
version (original, indonesian, english) to results/rq3/translations.csv, or
translations_pilot.csv with --pilot. Rows are appended as each chunk finishes,
and a rerun skips what is already there, so an interrupted run resumes where it
stopped. A JSON file next to the output records the model, prompt and
decoding settings. Each version is tagged with what replaced the local-only
sentiment words: nothing, their Indonesian or their English equivalents.

With --all-sentences it translates instead every sentence of the RQ3
languages (or --languages) that has a usable source and English reference,
except the few-shot examples, in its original form only, into
results/original_translations.csv. These are also RQ2's unmasked baseline.
Original translations already in results/rq3/translations.csv are copied in
rather than translated again, so RQ2's baseline and RQ3's original condition
are the same translations.

With --model, another model from neighbor.translation.MODELS translates the
same jobs into its own folder, results/rq3/<model>/ (rq3.results_dir), and
--all-sentences writes results/<model>/original_translations.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

from neighbor.data import LOCAL_LANGUAGES, load_sentences
from neighbor.translation import DEFAULT_MODEL, MAX_NEW_TOKENS, MODELS, Translator, build_prompt, load_few_shot
from rq3 import LANGUAGES, results_dir

VARIANTS = Path("results/rq3/variants.csv")
OUT = Path("results/rq3/translations.csv")
PILOT_OUT = Path("results/rq3/translations_pilot.csv")
ALL_OUT = Path("results/original_translations.csv")
CONDITIONS = ("original", "indonesian", "english")
FIELDS = ["language", "id", "split", "label", "condition", "source", "translation", "stopped"]


def jobs(variants: list[dict], pilot: int | None = None) -> list[dict]:
    """One job per sentence, language and version; with ``pilot``, only the first sentences per language."""
    seen: dict[str, int] = {}
    result = []
    for row in variants:
        seen[row["language"]] = seen.get(row["language"], 0) + 1
        if pilot is not None and seen[row["language"]] > pilot:
            continue
        for condition in CONDITIONS:
            result.append({
                "language": row["language"], "id": row["id"], "split": row["split"],
                "label": row["label"], "condition": condition, "source": row[condition],
            })
    return result


def sentence_jobs(languages, exclude: set[int], pilot: int | None = None) -> list[dict]:
    """One original-form job per usable sentence, leaving out the ``exclude`` ids."""
    result = []
    for language in languages:
        rows = [r for r in load_sentences(languages=(language, "english")) if r.id not in exclude]
        for row in rows[:pilot]:
            result.append({
                "language": language, "id": str(row.id), "split": row.split,
                "label": row.label, "condition": "original", "source": row.text[language],
            })
    return result


def copy_originals(source: Path, out: Path, wanted: set[tuple[str, str, str]]) -> int:
    """Start ``out`` with the wanted original translations already in ``source``."""
    if out.exists() or not source.exists():
        return 0
    with open(source, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["condition"] == "original" and key(r) in wanted]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({k: r[k] for k in FIELDS} for r in rows)
    return len(rows)


def key(row: dict) -> tuple[str, str, str]:
    return row["language"], str(row["id"]), row["condition"]


def already_done(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {key(row) for row in csv.DictReader(f)}


def output_paths(model: str = DEFAULT_MODEL) -> tuple[Path, Path, Path]:
    """(translations, pilot translations, all-sentences translations) for a model."""
    if model == DEFAULT_MODEL:
        return OUT, PILOT_OUT, ALL_OUT
    folder = results_dir(model)
    return (folder / OUT.name, folder / PILOT_OUT.name,
            ALL_OUT.parent / model / ALL_OUT.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pilot", type=int, help="translate only the first N sentences per language")
    parser.add_argument("--out", type=Path, help="output CSV (default: results/rq3/translations.csv)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=96, help="prompts translated between writes")
    parser.add_argument("--all-sentences", action="store_true",
                        help="every usable sentence, original form only (results/original_translations.csv)")
    parser.add_argument("--languages", nargs="+", choices=LOCAL_LANGUAGES, default=list(LANGUAGES),
                        help="languages for --all-sentences (default: the RQ3 languages)")
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL,
                        help=f"translation model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()
    rq3_out, pilot_out, all_out = output_paths(args.model)
    shots = load_few_shot()
    shot_ids = {str(s.id) for s in shots}

    copied = 0
    if args.all_sentences:
        out = args.out or all_out
        wanted = sentence_jobs(args.languages, {s.id for s in shots}, args.pilot)
        copied = copy_originals(rq3_out, out, {key(job) for job in wanted})
        if copied:
            print(f"Copied {copied} original translations from {rq3_out}")
    else:
        out = args.out or (pilot_out if args.pilot else rq3_out)
        with open(VARIANTS, newline="") as f:
            variants = list(csv.DictReader(f))
        if shot_ids & {row["id"] for row in variants}:
            raise SystemExit(f"Few-shot sentences {shot_ids} overlap the sentences to translate")
        wanted = jobs(variants, args.pilot)

    done = already_done(out)
    todo = [job for job in wanted if key(job) not in done]
    print(f"{len(done)} already translated in {out}, {len(todo)} to go")
    if not todo:
        return

    translator = Translator(batch_size=args.batch_size, model=args.model)
    _write_metadata(out, translator, shots, args, len(todo), copied, rq3_out)
    # Translating similar lengths together wastes less padding.
    todo.sort(key=lambda job: (job["language"], len(job["source"])))
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    started = time.time()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start:start + args.chunk]
            prompts = [build_prompt(job["language"], job["source"], shots) for job in chunk]
            for job, translation in zip(chunk, translator.translate(prompts)):
                writer.writerow({**job, "translation": translation.text, "stopped": int(translation.stopped)})
            f.flush()
            finished = start + len(chunk)
            elapsed = time.time() - started
            print(f"{finished}/{len(todo)} translated, {elapsed / 60:.1f} min, "
                  f"about {elapsed / finished * (len(todo) - finished) / 60:.1f} min left", flush=True)


def _write_metadata(out: Path, translator: Translator, shots, args, todo: int, copied: int = 0,
                    copied_from: Path = OUT) -> None:
    """Record the settings, adding one entry per run so a resumed run is visible."""
    import torch
    import transformers

    path = out.with_suffix(".json")
    metadata = json.loads(path.read_text()) if path.exists() else {
        "model": translator.model_id,
        "revision": translator.revision,
        "decoding": {"greedy": True, "max_new_tokens": MAX_NEW_TOKENS, "stop": "\\n", "dtype": "bfloat16"},
        "few_shot_ids": [s.id for s in shots],
        "example_prompt": build_prompt("balinese", "<source sentence>", shots),
        "runs": [],
    }
    device = torch.cuda.get_device_name() if translator.device == "cuda" else translator.device
    metadata["runs"].append({
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "translations": todo,
        "device": device,
        "batch_size": args.batch_size,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
    })
    if metadata["model"] != translator.model_id:
        raise SystemExit(f"{out} holds {metadata['model']} translations, not {translator.model_id}")
    if copied:
        metadata["copied"] = {"from": str(copied_from), "translations": copied}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
