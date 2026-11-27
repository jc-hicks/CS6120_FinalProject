"""Five-shot sentence translation with Gemma 4 E4B, shared by RQ2 and RQ3.

    from neighbor.translation import Translator, build_prompt, load_few_shot
    shots = load_few_shot()
    translator = Translator()
    translator.translate([build_prompt("balinese", text, shots) for text in sources])

The model is the base (not instruction-tuned) google/gemma-4-E4B, pinned to one
commit, with greedy decoding. A base model continues text, so the prompt is a
short instruction followed by five parallel examples, and the translation is
what the model writes after the last "English:", up to the end of the line.

Every prompt shows the same five training sentences (results/few_shot.csv) in
the source language, so RQ2's unmasked baseline and RQ3's original condition
are the same translations. RQ3's substituted versions keep the source
language's name in the prompt, although a few words are Indonesian or English.

Needs ``pip install torch transformers`` and a GPU with about 16 GB free for the
bf16 weights. They are imported only when a translator is built, so
``build_prompt`` and ``load_few_shot`` keep to the standard library.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from neighbor.data import Sentence, load_sentences

MODEL = "google/gemma-4-E4B"
REVISION = "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"
FEW_SHOT_PATH = Path(__file__).resolve().parent.parent / "results" / "few_shot.csv"
MAX_NEW_TOKENS = 256   # the longest English reference is 107 words

LANGUAGE_NAMES = {
    "acehnese": "Acehnese",
    "balinese": "Balinese",
    "banjarese": "Banjarese",
    "buginese": "Buginese",
    "javanese": "Javanese",
    "madurese": "Madurese",
    "minangkabau": "Minangkabau",
    "ngaju": "Ngaju",
    "sundanese": "Sundanese",
    "toba_batak": "Toba Batak",
    "indonesian": "Indonesian",
    "english": "English",
}


def load_few_shot(path: Path = FEW_SHOT_PATH) -> list[Sentence]:
    """The five prompt examples, in prompt order, with all their languages."""
    with open(path, newline="") as f:
        ids = [int(row["id"]) for row in sorted(csv.DictReader(f), key=lambda r: int(r["order"]))]
    train = {r.id: r for r in load_sentences("train")}
    return [train[i] for i in ids]


def build_prompt(language: str, source: str, shots: Sequence[Sentence], target: str = "english") -> str:
    """The five-shot prompt for one sentence, ending with "English:"."""
    if "\n" in source:
        raise ValueError("Source sentences must be on one line")
    src, tgt = LANGUAGE_NAMES[language], LANGUAGE_NAMES[target]
    lines = [f"Translate the following sentences from {src} to {tgt}.", ""]
    for shot in shots:
        lines += [f"{src}: {shot.text[language]}", f"{tgt}: {shot.text[target]}", ""]
    lines += [f"{src}: {source}", f"{tgt}:"]
    return "\n".join(lines)


@dataclass(frozen=True)
class Translation:
    text: str
    # False if the model reached MAX_NEW_TOKENS without ending the line, so the
    # translation may be cut off or the model may have rambled.
    stopped: bool


def first_line(generated: str) -> Translation:
    """The translation in a generated continuation: its first line, stripped."""
    line, newline, _ = generated.partition("\n")
    return Translation(line.strip(), bool(newline))


class Translator:
    """Translates prompts built by ``build_prompt`` with greedy decoding."""

    def __init__(self, device: str | None = None, batch_size: int = 16):
        """Load the pinned model in bf16.

        Args:
            device: "cuda", "mps" or "cpu". None picks the first available.
            batch_size: Prompts per generate call. Prompts are batched by
                length, with left padding.
        """
        import importlib.util

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.device = device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        # With accelerate (preinstalled on Colab) the weights load straight onto
        # the device; without it they pass through CPU memory first.
        if importlib.util.find_spec("accelerate"):
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=torch.bfloat16, device_map=self.device,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=torch.bfloat16,
            ).to(self.device)
        self.model.eval()

    def translate(self, prompts: Sequence[str], max_new_tokens: int = MAX_NEW_TOKENS) -> list[Translation]:
        """Translate each prompt, returning results in the order given."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results: dict[int, Translation] = {}
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            inputs = self.tokenizer(
                [prompts[i] for i in batch], return_tensors="pt", padding=True,
            ).to(self.model.device)
            with self._torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    do_sample=False, temperature=None, top_k=None, top_p=None,
                    max_new_tokens=max_new_tokens,
                    stop_strings=["\n"], tokenizer=self.tokenizer,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            generated = self.tokenizer.batch_decode(
                output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            )
            for i, text in zip(batch, generated):
                results[i] = first_line(text)
        return [results[i] for i in range(len(prompts))]
