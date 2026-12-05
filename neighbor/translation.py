"""Five-shot sentence translation with Gemma 4 E4B, shared by RQ2 and RQ3.

    from neighbor.translation import Translator, build_prompt, load_few_shot
    shots = load_few_shot()
    translator = Translator()                      # Gemma 4 E4B
    translator = Translator(model="qwen3-4b")      # the second model
    translator.translate([build_prompt("balinese", text, shots) for text in sources])

The main model is the base (not instruction-tuned) google/gemma-4-E4B, pinned to
one commit, with greedy decoding. MODELS lists the others, each pinned too:
Qwen/Qwen3-4B-Base, a base model of similar size with a standard transformer
architecture, is the second model, which the proposal feedback asked for. It
was chosen over Qwen2.5-3B, which translated worse in a 300-translation pilot.
Every model gets the same prompt and decoding. A base model continues text, so the prompt is a
short instruction followed by five parallel examples, and the translation is
what the model writes after the last "English:", up to the end of the line.

Every prompt shows the same five training sentences (results/few_shot.csv) in
the source language, so RQ2's unmasked baseline and RQ3's original condition
are the same translations. RQ3's substituted versions keep the source
language's name in the prompt, although a few words are Indonesian or English.

Needs ``pip install torch transformers accelerate`` and a GPU with about 16 GB
free for the bf16 weights, such as a Colab L4 or A100. On an Apple GPU, which
shares memory with the CPU, 5.6 GB of those weights stay in the checkpoint file
instead (see ``load_mapped``), so a Mac with 24 GB can run it. They are imported
only when a translator is built, so ``build_prompt`` and ``load_few_shot`` keep
to the standard library.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from neighbor.data import Sentence, load_sentences

# Short name -> (Hugging Face model, pinned commit). All base models.
MODELS = {
    "gemma-4-e4b": ("google/gemma-4-E4B", "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd"),
    "qwen3-4b": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
}
DEFAULT_MODEL = "gemma-4-e4b"
MODEL, REVISION = MODELS[DEFAULT_MODEL]
FEW_SHOT_PATH = Path(__file__).resolve().parent.parent / "results" / "few_shot.csv"
SMALL_GPU_BYTES = 20 * 1024**3   # below this, Gemma 4 loads with load_mapped
MAX_NEW_TOKENS = 256   # the longest English reference is 107 words
# Gemma 4's per-layer embedding table: one row per token, 5.6 GB in bf16.
PER_LAYER_EMBEDDINGS = "model.language_model.embed_tokens_per_layer.weight"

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


def load_mapped(device: str):
    """Load the model with its per-layer embedding table left in the checkpoint file.

    The table (``PER_LAYER_EMBEDDINGS``) is a third of the weights, but each
    forward pass reads only the rows of the tokens in the batch. Memory-mapping
    it from the safetensors file means only those rows are read into memory,
    and the lookup runs on the CPU. The weights are the same bf16 values and
    the lookup's scaling (by 16) is exact, so the model computes what the
    standard loader's would. Everything else goes to ``device`` one tensor at a
    time, so loading never holds two copies of the weights.

    Built for Apple GPUs, whose memory the CPU shares: the standard loader needs
    16 GB there, this one about 10.4 GB.
    """
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    with init_empty_weights():   # parameters on "meta"; buffers built at init stay real
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)

    expected = set(model.state_dict())
    with safe_open(path, framework="pt") as f:
        names = set(f.keys())
        missing = expected - names - set(model._tied_weights_keys)
        # The last num_kv_shared_layers reuse earlier layers' keys and values, so
        # the model has no slot for their k/v weights; from_pretrained drops them too.
        text_config = config.get_text_config()
        first_shared = text_config.num_hidden_layers - text_config.num_kv_shared_layers
        unused = {name for name in names - expected if _kv_shared_weight(name, first_shared)}
        if missing or names - expected - unused:
            raise ValueError(f"Checkpoint and model disagree: missing {sorted(missing)[:5]}, "
                             f"unexpected {sorted(names - expected - unused)[:5]}")
        for name in sorted(names - unused - {PER_LAYER_EMBEDDINGS}):
            set_module_tensor_to_device(model, name, device, value=f.get_tensor(name))

    text = model.model.language_model
    text.embed_tokens_per_layer = _MappedEmbedding(
        _memory_mapped(path, PER_LAYER_EMBEDDINGS), text.embed_tokens_per_layer.scalar_embed_scale,
    )
    model.tie_weights()
    if model.lm_head.weight is not text.embed_tokens.weight:
        raise RuntimeError("lm_head is not tied to the input embeddings")
    # Buffers computed at init (rotary frequencies, embedding scales) are still on the CPU.
    model.to(device)
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"Weights left unloaded: {leftover[:5]}")
    return model.eval()


def _kv_shared_weight(name: str, first_shared: int) -> bool:
    """Whether a checkpoint tensor is a k/v weight of a layer that shares its cache."""
    import re

    m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.self_attn\.(?:k_proj|v_proj|k_norm)\.weight", name)
    return bool(m) and int(m.group(1)) >= first_shared


def _memory_mapped(path: str, name: str):
    """A bf16 tensor from a safetensors file, read from disk only where indexed."""
    import json
    import struct
    import warnings

    import numpy as np
    import torch

    with open(path, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(header_size))[name]
    if info["dtype"] != "BF16":
        raise ValueError(f"{name} is {info['dtype']}, expected BF16")
    start, _ = info["data_offsets"]
    array = np.memmap(path, dtype=np.uint16, mode="r", offset=8 + header_size + start, shape=tuple(info["shape"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # read-only memory map
        return torch.from_numpy(array).view(torch.bfloat16)


def _MappedEmbedding(weight, scale: float):
    """An embedding lookup on a memory-mapped CPU table, returned on the ids' device.

    Matches Gemma4TextScaledWordEmbedding: rows times ``scale``, in bf16. The
    table is a plain attribute, not a parameter, so ``model.to`` leaves it in
    place.
    """
    import torch

    class MappedEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = weight
            self.scale = torch.tensor(scale, dtype=weight.dtype)

        def forward(self, input_ids):
            rows = self.table[input_ids.cpu()]
            return (rows * self.scale).to(input_ids.device)

    return MappedEmbedding()


class Translator:
    """Translates prompts built by ``build_prompt`` with greedy decoding."""

    def __init__(self, device: str | None = None, batch_size: int = 16, model: str = DEFAULT_MODEL):
        """Load a pinned model in bf16.

        Args:
            device: "cuda", "mps" or "cpu". None picks the first available.
            batch_size: Prompts per generate call. Prompts are batched by
                length, with left padding.
            model: a short name from MODELS.
        """
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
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
        self.name = model
        self.model_id, self.revision = MODELS[model]
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision, padding_side="left")
        # With accelerate (preinstalled on Colab) the weights load straight onto
        # the device; without it they pass through CPU memory first. Only
        # Gemma 4 needs the memory-mapped loader: on a Mac, and on GPUs with
        # less than 20 GB such as Colab's free T4 (15 GB), where its 16 GB of
        # weights would not fit. Qwen3-4B (8 GB) fits as it is.
        small_gpu = (self.device == "cuda"
                     and torch.cuda.get_device_properties(0).total_memory < SMALL_GPU_BYTES)
        if model == DEFAULT_MODEL and (self.device == "mps" or small_gpu):
            self.model = load_mapped(self.device)
        elif importlib.util.find_spec("accelerate"):
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, revision=self.revision, dtype=torch.bfloat16, device_map=self.device,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, revision=self.revision, dtype=torch.bfloat16,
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
