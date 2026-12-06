"""Tests for rq1.early (the notebooks' optional last cell). Run with:
python3 -m unittest discover tests

Uses a tiny random Qwen2 model on the CPU (no download); skipped without
torch and transformers.
"""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rq1 import build_notebooks, early

HAS_TORCH = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"))


class OffsetTokenizer:
    """One token per character after a BOS token, with offsets, ids below 128."""

    def __call__(self, text, return_tensors=None, add_special_tokens=True, return_offsets_mapping=False):
        ids = ([1] if add_special_tokens else []) + [2 + ord(c) % 126 for c in text]
        if return_offsets_mapping:
            return {"input_ids": ids, "offset_mapping": [(0, 0)] * add_special_tokens
                    + [(i, i + 1) for i in range(len(text))]}
        if return_tensors == "pt":
            import torch
            from transformers import BatchEncoding
            return BatchEncoding({"input_ids": torch.tensor([ids]),
                                  "attention_mask": torch.ones(1, len(ids), dtype=torch.long)})
        return {"input_ids": ids}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class HelperTests(unittest.TestCase):
    def test_query_end_and_token_index(self):
        prompt = 'Javanese: "omah" - English: "house"\nJavanese: "awu" - English: "'
        end = early.query_end(prompt, "awu")
        self.assertEqual(prompt[end - 3:end], "awu")
        self.assertEqual(early.token_index(OffsetTokenizer(), prompt, end), end)   # BOS shifts by one

    def test_inspect_prompt_is_language_neutral(self):
        self.assertNotRegex(early.INSPECT_PROMPT.replace('"x"', ""), r"[a-wyz]{3,}")


class NotebookTests(unittest.TestCase):
    def test_last_cell_only(self):
        for cluster, name in ((True, "rq1_followup_cluster.ipynb"), (False, "rq1_followup_local.ipynb")):
            cells = build_notebooks.followup(cluster)["cells"]
            uses = [i for i, c in enumerate(cells) if "run_patchscope" in "".join(c["source"])]
            self.assertEqual(uses, [len(cells) - 1], name)
            saved = json.loads((ROOT / "rq1" / name).read_text(encoding="utf-8"))
            self.assertEqual(saved["cells"], cells, f"{name} is out of date: python -m rq1.build_notebooks")


@unittest.skipUnless(HAS_TORCH, "needs torch and transformers")
class EarlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from rq1 import lens
        torch.manual_seed(0)
        config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
        cls.model = Qwen2ForCausalLM(config).eval()
        cls.tok = OffsetTokenizer()
        cls.parts = lens.lens_parts(cls.model)
        cls.items = {lang: [{"local": f"lok{i}", "ind": f"ind{i % 9}", "eng": [f"en{i}", f"zz{i}"],
                             "ind_tok": 3 + i, "eng_toks": [40 + i]} for i in range(12)]
                     for lang in ("min", "bug")}

    def test_own_state_changes_nothing_other_state_does(self):
        self.assertLess(early.check_patching(self.model, self.tok, self.parts), 1e-4)
        text = "The capital of France is Paris"
        other = early.states_at(self.model, self.tok, "Something else entirely", 3)
        clean = early.clean_logits(self.model, self.tok, text)
        patched = early.patched_logits(self.model, self.tok, self.parts, text, 2, 2, other[2])
        self.assertGreater(float((patched - clean).abs().max()), 1e-4)

    def test_runs_save_resumable_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {k: os.path.join(tmp, f"{k}.csv") for k in ("scope", "patch", "retr")}
            early.run_patchscope(self.model, self.tok, self.parts, self.items, paths["scope"], "tiny",
                                 n_words=3, languages=["min"])
            early.run_patchscope(self.model, self.tok, self.parts, self.items, paths["scope"], "tiny",
                                 n_words=3, languages=["min", "bug"])
            scope = pd.read_csv(paths["scope"])
            self.assertEqual(len(scope), 2 * 3 * 3)              # 2 languages, 3 words, layers 1-3
            self.assertTrue(set(scope["decoded_as"]) <= {"local", "indonesian", "english", "other"})

            # Make every word "correct" so patching has answers to preserve.
            correct = {lang: [{**it, "eng_toks": list(range(128))} for it in items]
                       for lang, items in self.items.items()}
            early.run_patching(self.model, self.tok, self.parts, correct, paths["patch"], "tiny",
                               n_words=4, max_correct=2, languages=["min"])
            patch = pd.read_csv(paths["patch"])
            self.assertEqual(len(patch), 2 * 4 * 3)              # 2 words, 4 conditions, 3 layers
            self.assertTrue(((patch["retained"] - 1).abs() < 1e-4).all())   # all tokens count: nothing lost

            early.run_retrieval(self.model, self.tok, self.items, paths["retr"], "tiny", n_words=10,
                                languages=["min"])
            retr = pd.read_csv(paths["retr"])
            self.assertTrue((retr["rank_ind"] >= 1).all() and (retr["rank_ind"] <= retr["candidates_ind"]).all())
            tables = early.summarize(scope, patch, retr)
            self.assertEqual(set(tables), {"patchscope", "patching", "retrieval"})


if __name__ == "__main__":
    unittest.main()
