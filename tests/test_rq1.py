"""Run with: python3 -m unittest discover tests, or run this file directly.

The lens tests build a tiny random Qwen2 model on the CPU (no download) and
are skipped without torch and transformers.
"""

import importlib.util
import ast
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from neighbor import stats, translation
from rq1 import MODELS, analysis, build_notebooks, words

HAS_TORCH = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"))


class CharTokenizer:
    """A stand-in tokenizer: one token per character, ids below a small vocabulary."""

    vocab = 128

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = ([1] if add_special_tokens else []) + [2 + ord(c) % (self.vocab - 2) for c in text]
        if return_tensors == "pt":
            import torch
            from transformers import BatchEncoding
            return BatchEncoding({"input_ids": torch.tensor([ids]),
                                  "attention_mask": torch.ones(1, len(ids), dtype=torch.long)})
        return {"input_ids": ids}


USABLE = [
    {"indonesian": "abu", "local": "lebu", "lang": "jav"},
    {"indonesian": "abu", "local": "Lebu", "lang": "jav"},      # duplicate local word
    {"indonesian": "rumah", "local": "omah", "lang": "jav"},
    {"indonesian": "kucing", "local": "kunceng", "lang": "jav"},  # same first letter as Indonesian
    {"indonesian": "ekor", "local": "buntut", "lang": "jav"},    # Indonesian starts like its English
    {"indonesian": "anjing", "local": "asu", "lang": "min"},
]
ENGLISH = [{"indonesian": "abu", "english": "cinder"}, {"indonesian": "abu", "english": "dust"},
           {"indonesian": "rumah", "english": "house"}, {"indonesian": "rumah", "english": "living room"},
           {"indonesian": "kucing", "english": "cat"}, {"indonesian": "ekor", "english": "end"},
           {"indonesian": "anjing", "english": "dog"}]


class WordTests(unittest.TestCase):
    def test_filters(self):
        senses = words.english_senses(ENGLISH)
        self.assertEqual(senses["rumah"], {"house"})     # multi-word senses dropped
        items = words.build_items(USABLE, "jav", senses, CharTokenizer())
        self.assertEqual([i["local"] for i in items], ["lebu", "omah"])
        self.assertEqual(items[0]["eng"], ["cinder", "dust"])

    def test_examples_never_share_meaning(self):
        pool = [{"local": f"l{i}", "ind": f"w{i % 4}", "eng": ["e"]} for i in range(40)]
        for item, examples in words.sample_run(pool, 20, seed=3):
            self.assertEqual(len(examples), 5)
            self.assertTrue(all(ex["ind"] != item["ind"] for ex in examples))

    def test_sampling_reproduces_the_first_run(self):
        # The first run: random.seed(0), sample the words, then each word's examples in turn.
        pool = [{"local": f"l{i}", "ind": f"w{i}", "eng": ["e"]} for i in range(60)]
        random.seed(0)
        first = []
        for item in random.sample(pool, 15):
            candidates = [x for x in pool if x["ind"].lower() != item["ind"].lower()]
            first.append((item, random.sample(candidates, 5)))
        self.assertEqual(words.sample_run(pool, 15, seed=0), first)

    def test_prompts(self):
        query = {"local": "awu", "ind": "abu", "eng": ["ash"]}
        shots = [{"local": "omah", "ind": "rumah", "eng": ["home", "house"]}]
        self.assertEqual(words.make_prompt("Javanese", query, shots),
                         'Javanese: "omah" - English: "home"\nJavanese: "awu" - English: "')
        control = words.make_prompt("Javanese", query, shots, target="indonesian")
        self.assertEqual(control, 'Javanese: "omah" - Indonesian: "rumah"\nJavanese: "awu" - Indonesian: "')
        self.assertNotIn("English", control)

    def test_edit_distance(self):
        self.assertEqual(words.edit_distance("abu", "abu"), 0.0)
        self.assertAlmostEqual(words.edit_distance("awu", "abu"), 1 / 3)
        self.assertEqual(words.edit_distance("asu", "xyz"), 1.0)
        self.assertEqual(words.edit_distance("Omah", "omah"), 0.0)


class SettingTests(unittest.TestCase):
    def test_gemma_matches_rq2_rq3(self):
        self.assertEqual(MODELS["gemma"]["id"], translation.MODEL)
        self.assertEqual(MODELS["gemma"]["revision"], translation.REVISION)

    def test_middle_layers(self):
        self.assertEqual(analysis.middle_layers(42), list(range(14, 28)))
        self.assertEqual(analysis.middle_layers(28), list(range(9, 18)))


def similarity_rows(n_layers=6, langs=("min", "bug"), n_words=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for lang in langs:
        for w in range(n_words):
            distance = 0.8 if w % 2 else 0.2
            for layer in range(n_layers + 1):
                rows.append({"lang": lang, "local": f"{lang}{w}", "edit_distance": distance, "layer": layer,
                             "sim_ind": 0.6 + 0.01 * rng.normal(), "base_ind": 0.5,
                             "sim_eng_best": 0.55, "base_eng_best": 0.5, "sim_eng_first": 0.52,
                             "base_eng_first": 0.5})
    return pd.DataFrame(rows)


class AnalysisTests(unittest.TestCase):
    def test_first_stable_layer(self):
        ok = pd.Series([False, True, False, True, True], index=range(5))
        self.assertEqual(analysis.first_stable_layer(ok), 3)

    def test_similarity_gap(self):
        gaps = analysis.similarity_gap(similarity_rows(), resamples=200)
        mid = gaps[(gaps["layer"] == "mid") & (gaps["lang"] == "all") & (gaps["subset"] == "all")].iloc[0]
        self.assertAlmostEqual(mid["diff"], 0.05, delta=0.01)   # (0.6 - 0.5) - (0.55 - 0.5)
        self.assertGreater(mid["diff_low"], 0)
        spelling = gaps[(gaps["subset"] == "spelling") & (gaps["lang"] == "min") & (gaps["layer"] == 0)]
        self.assertEqual(int(spelling["words"].iloc[0]), 4)       # the odd words, distance 0.8

    def test_language_summary_feeds_neighbor_stats(self):
        langs = list(analysis.LANG_NAMES)
        rows = []
        for k, lang in enumerate(langs):
            for w in range(3):
                for layer in range(5):
                    rows.append({"lang": lang, "local": f"w{w}", "layer": layer, "p_ind": 0.001 * (layer == k % 5),
                                 "p_eng": 0.1 * layer, "correct": w == 0})
        main = pd.DataFrame(rows)
        closeness = {lang: 1 - i / 10 for i, lang in enumerate(langs)}
        peaks = analysis.language_summary(main, None, None, closeness)
        self.assertEqual(len(peaks), 10)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "peaks.csv")
            peaks.to_csv(path, index=False, na_rep="nan")
            stats.main(["correlation", path, "--x", "closeness", "--y", "peak_layer"])


class NetworkFigureTests(unittest.TestCase):
    def test_blocks_cover_every_layer_once(self):
        from rq1.figure import layer_blocks
        for n_layers in (42, 28):
            blocks = layer_blocks(n_layers)
            self.assertEqual(len(blocks), 8)
            covered = [layer for a, b in blocks for layer in range(a, b + 1)]
            self.assertEqual(covered, list(range(n_layers + 1)))

    def test_values_come_from_the_files(self):
        from rq1 import figure
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "gemma-4-E4B")
            os.makedirs(folder)
            layers = range(9)
            pd.DataFrame([{"experiment": "main", "subset": "correct", "lang": "all", "layer": l,
                           "p_eng": l / 10, "p_ind": 0.0} for l in layers]).to_csv(
                os.path.join(folder, "layer_curves.csv"), index=False)
            pd.DataFrame([{"experiment": "main", "subset": "correct", "lang": "all", "layer": l,
                           "median_rank_eng": 5000 if l < 6 else 3} for l in layers]).to_csv(
                os.path.join(folder, "rank_view.csv"), index=False)
            pd.DataFrame([{"layer": l, "decoded_as": "indonesian" if 2 <= l <= 5 else "english"}
                          for l in range(1, 8) for _ in range(4)]).to_csv(
                os.path.join(folder, "early_patchscope.csv"), index=False)
            panel = figure.load_network(folder)
            self.assertEqual(panel["source"], "patchscope")
            self.assertEqual(panel["decodable"], 6)
            self.assertEqual(panel["n_layers"], 8)
            self.assertEqual(np.nansum(panel["values"]["local"]), 0)     # never decoded as local
            strongest = [max(panel["values"], key=lambda f: np.nan_to_num(panel["values"][f][k])) for k in range(8)]
            self.assertIn("indonesian", strongest)
            self.assertTrue(np.isnan(panel["rings"][:3]).all())         # no rings before layer 6
            figure.main(["--results", tmp, "--out", os.path.join(tmp, "fig", "net")])
            self.assertTrue(os.path.exists(os.path.join(tmp, "fig", "net.pdf")))

    def test_retrieval_and_patching_drive_the_network(self):
        from rq1 import figure
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "qwen2.5-7b")
            os.makedirs(folder)
            layers = range(9)
            pd.DataFrame([{"experiment": "main", "subset": "correct", "lang": "all", "layer": l,
                           "p_eng": l / 10, "p_ind": 0.0} for l in layers]).to_csv(
                os.path.join(folder, "layer_curves.csv"), index=False)
            pd.DataFrame([{"experiment": "main", "subset": "correct", "lang": "all", "layer": l,
                           "median_rank_eng": 5000 if l < 6 else 3} for l in layers]).to_csv(
                os.path.join(folder, "rank_view.csv"), index=False)
            pd.DataFrame([{"layer": l, "top1_ind": 0.2 if l < 4 else 0.05, "top1_eng": 0.1,
                           "rank_ind": 10, "rank_eng": 20} for l in layers]).to_csv(
                os.path.join(folder, "early_retrieval_summary.csv"), index=False)
            rows = []
            for l in range(1, 8):
                for w in range(4):
                    late = l >= 5   # from layer 5 on, even an unrelated word keeps the answer
                    for cond, ok in (("indonesian", True), ("english", w > 0),
                                     ("unrelated_indonesian", late), ("unrelated_english", late)):
                        rows.append({"lang": "min", "local": f"w{w}", "layer": l, "condition": cond,
                                     "still_correct": ok})
            pd.DataFrame(rows).to_csv(os.path.join(folder, "early_patching.csv"), index=False)
            panel = figure.load_network(folder)
            self.assertEqual(panel["source"], "retrieval")
            self.assertEqual(set(panel["values"]), {"indonesian", "english"})
            self.assertAlmostEqual(panel["raw"]["indonesian"][0], 0.2)
            self.assertEqual(panel["patch"]["last"], 4)
            self.assertAlmostEqual(np.nanmax(panel["patch"]["indonesian"]), 1.0)
            self.assertAlmostEqual(np.nanmax(panel["patch"]["english"]), 0.75)
            self.assertTrue(np.isnan(panel["patch"]["indonesian"][-1]))   # block after the transfer layer
            figure.main(["--results", tmp, "--out", os.path.join(tmp, "fig", "net")])
            self.assertTrue(os.path.exists(os.path.join(tmp, "fig", "net.pdf")))


class NotebookTests(unittest.TestCase):
    def test_cluster_code_runs_without_the_repo(self):
        nb = build_notebooks.followup(cluster=True)
        shared = next("".join(c["source"]) for c in nb["cells"] if "def run_all" in "".join(c["source"]))
        self.assertIn("def run_all", shared)
        self.assertNotIn("from rq1", shared)
        namespace = {"__name__": "cluster_notebook"}
        exec(compile(shared, "shared", "exec"), namespace)
        self.assertEqual(namespace["spearman"]([1, 2, 3], [1, 3, 2]), stats.spearman([1, 2, 3], [1, 3, 2]))
        self.assertEqual(namespace["MODELS"], MODELS)

    def test_generated_notebooks_are_current(self):
        for name, nb in (("rq1_followup_cluster.ipynb", build_notebooks.followup(True)),
                         ("rq1_followup_local.ipynb", build_notebooks.followup(False))):
            saved = json.loads((ROOT / "rq1" / name).read_text(encoding="utf-8"))
            self.assertEqual(saved["cells"], nb["cells"],
                             f"{name} is out of date: run python -m rq1.build_notebooks")

    def test_batch_script_is_current_and_self_contained(self):
        script = build_notebooks.cluster_script()
        saved = (ROOT / "rq1" / "rq1_cluster_run.py").read_text(encoding="utf-8")
        self.assertEqual(saved, script, "rq1_cluster_run.py is out of date: run python -m rq1.build_notebooks")
        ast.parse(script)
        self.assertNotRegex(script, r"(?m)^\s*(from|import) (rq1|neighbor)")
        self.assertLess(script.index("HF_HOME"), script.index("import torch"))


@unittest.skipUnless(HAS_TORCH, "needs torch and transformers")
class LensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from rq1 import lens
        torch.manual_seed(0)
        config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        cls.model = Qwen2ForCausalLM(config).eval()
        cls.tokenizer = CharTokenizer()
        cls.parts = lens.lens_parts(cls.model)
        cls.lens = lens

    def test_parts(self):
        self.assertEqual(self.parts["norm_name"], "model.norm")
        self.assertIsNone(self.parts["softcap"])
        self.assertEqual(self.parts["n_layers"], 3)

    def test_lens_reproduces_logits(self):
        self.assertLess(self.lens.check_lens(self.model, self.tokenizer, self.parts), 1e-4)

    def test_layer_probs_and_ranks(self):
        probs = self.lens.layer_probs(self.model, self.tokenizer, self.parts, 'Word: "awu" - English: "')
        self.assertEqual(tuple(probs.shape), (4, 128))
        t = self.lens.track(probs, 5, [7, 9])
        self.assertTrue(np.allclose(t["p_eng"], probs[:, [7, 9]].sum(-1).numpy()))
        top = probs.argmax(-1)
        self.assertTrue(all(t["rank_ind"][i] == 1 for i in range(4) if top[i] == 5))
        self.assertTrue(((t["rank_ind"] >= 1) & (t["rank_ind"] <= 128)).all())

    def test_runs_write_resumable_csvs(self):
        from rq1 import experiments
        items = {lang: [{"local": f"l{i}", "ind": f"w{i}", "eng": ["a", "b"], "ind_tok": 3 + i % 50,
                         "eng_toks": [60 + i % 30]} for i in range(12)] for lang in ("min", "bug")}
        probs_fn = lambda p: self.lens.layer_probs(self.model, self.tokenizer, self.parts, p)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "main.csv")
            experiments.run_tracking(probs_fn, items, "english", path, "tiny", n_words=4, languages=["min"])
            experiments.run_tracking(probs_fn, items, "english", path, "tiny", n_words=4, languages=["min", "bug"])
            main = pd.read_csv(path)
            self.assertEqual(len(main), 2 * 4 * 4)   # two languages, four words, four layers, min not redone
            sim_path = os.path.join(tmp, "sim.csv")
            experiments.run_similarity(self.model, self.tokenizer, items, sim_path, "tiny", n_words=3,
                                       languages=["min"])
            sim = pd.read_csv(sim_path)
            self.assertTrue((sim["sim_eng_best"] >= sim["sim_eng_first"] - 1e-6).all())

    def test_learned_lens(self):
        texts = ["Nikmati cicilan hingga dua belas bulan", "Enjoy instalments for twelve months"] * 3
        xtx, xty, n = self.lens.ridge_accumulate(self.model, self.tokenizer, self.parts, texts)
        maps = self.lens.ridge_solve(xtx, xty, 0.01)
        self.assertEqual(len(maps), 3)
        probs = self.lens.learned_layer_probs(self.model, self.tokenizer, self.parts, maps, "Enjoy")
        self.assertTrue(np.allclose(probs.sum(-1).numpy(), 1, atol=1e-4))
        fit = self.lens.lens_agreement(self.model, self.tokenizer, self.parts, maps, texts[:2])
        self.assertEqual(fit[-1]["learned_lens_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
