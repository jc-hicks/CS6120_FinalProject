"""Translate RQ2's masked sentences and their controls into English.

Run from the repo root on a GPU (rq2_translate_colab.ipynb does this on Colab):

    python3 -m rq2.translate --pilot 10    # the first 10 sentences per language
    python3 -m rq2.translate               # every row of results/rq2/masks.csv
    python3 -m rq2.translate --model qwen3-4b

Reads results/rq2/masks.csv (built by rq2.masks) and writes one row per
sentence, language and condition to results/rq2/masked.csv, with the same
model, prompt and decoding as RQ3 (neighbor.translation). Rows are appended as
each chunk finishes and a rerun skips what is already there, so an interrupted
run resumes. A JSON file next to the output records the settings.

A masked sentence is often identical to another condition's (the shared word
masked in one is the control of local-only in another), so each distinct
sentence is translated once and its translation written to every row that
uses it. Greedy decoding makes this the same as translating each row.

The unmasked baseline is results/original_translations.csv, from
``python3 -m rq3.translate --all-sentences --languages ...``. Then

    python3 -m neighbor.stats masking results/original_translations.csv \\
        results/rq2/masked.csv --out results/rq2/masking.csv

With --model, results go to results/rq2/<model>/masked.csv.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from neighbor.translation import DEFAULT_MODEL, MODELS, Translator, build_prompt, load_few_shot
from rq2.masks import FIELDS as MASK_FIELDS
from rq2.masks import OUT as MASKS
from rq3.translate import _write_metadata, already_done, key

OUT = Path("results/rq2/masked.csv")
PILOT_OUT = Path("results/rq2/masked_pilot.csv")
FIELDS = MASK_FIELDS + ["translation", "stopped"]


def output_paths(model: str = DEFAULT_MODEL) -> tuple[Path, Path]:
    """(translations, pilot translations) for a model."""
    if model == DEFAULT_MODEL:
        return OUT, PILOT_OUT
    return OUT.parent / model / OUT.name, OUT.parent / model / PILOT_OUT.name


def jobs(masks: list[dict], pilot: int | None = None) -> list[dict]:
    """The rows to translate; with ``pilot``, only the first sentences per language."""
    if pilot is None:
        return masks
    kept: dict[str, list[str]] = {}
    result = []
    for row in masks:
        ids = kept.setdefault(row["language"], [])
        if row["id"] not in ids:
            if len(ids) >= pilot:
                continue
            ids.append(row["id"])
        result.append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pilot", type=int, help="translate only the first N sentences per language")
    parser.add_argument("--masks", type=Path, default=MASKS)
    parser.add_argument("--out", type=Path, help="output CSV (default: results/rq2/masked.csv)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=96, help="sentences translated between writes")
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL,
                        help=f"translation model (default: {DEFAULT_MODEL})")
    args = parser.parse_args()
    full_out, pilot_out = output_paths(args.model)
    out = args.out or (pilot_out if args.pilot else full_out)

    with open(args.masks, newline="") as f:
        masks = list(csv.DictReader(f))
    done = already_done(out)
    todo = [row for row in jobs(masks, args.pilot) if key(row) not in done]
    # Each distinct sentence once; similar lengths together waste less padding.
    sources = sorted({(row["language"], row["source"]) for row in todo}, key=lambda s: (s[0], len(s[1])))
    print(f"{len(done)} already translated in {out}, {len(todo)} rows to go "
          f"({len(sources)} distinct sentences)")
    if not todo:
        return

    shots = load_few_shot()
    translator = Translator(batch_size=args.batch_size, model=args.model)
    _write_metadata(out, translator, shots, args, len(sources))
    rows_for: dict[tuple[str, str], list[dict]] = {}
    for row in todo:
        rows_for.setdefault((row["language"], row["source"]), []).append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    started = time.time()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for start in range(0, len(sources), args.chunk):
            chunk = sources[start:start + args.chunk]
            prompts = [build_prompt(language, source, shots) for language, source in chunk]
            for sentence, translation in zip(chunk, translator.translate(prompts)):
                for row in rows_for[sentence]:
                    writer.writerow({**{k: row[k] for k in MASK_FIELDS},
                                     "translation": translation.text, "stopped": int(translation.stopped)})
            f.flush()
            finished = start + len(chunk)
            elapsed = time.time() - started
            print(f"{finished}/{len(sources)} sentences translated, {elapsed / 60:.1f} min, "
                  f"about {elapsed / finished * (len(sources) - finished) / 60:.1f} min left", flush=True)


if __name__ == "__main__":
    main()
