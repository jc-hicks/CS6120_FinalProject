"""Run with: python3 -m unittest discover tests, or run this file directly.

Covers prompts and bookkeeping only, so it runs without torch or the model.
"""

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.data import LANGUAGES, load_sentences
from neighbor.translation import FEW_SHOT_PATH, LANGUAGE_NAMES, build_prompt, first_line, load_few_shot
from rq3.translate import CONDITIONS, FIELDS, already_done, jobs, key


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shots = load_few_shot()

    def test_few_shot_follows_the_file_order_and_has_every_language(self):
        with open(FEW_SHOT_PATH, newline="") as f:
            ids = [int(row["id"]) for row in csv.DictReader(f)]
        self.assertEqual([s.id for s in self.shots], ids)
        for shot in self.shots:
            self.assertEqual(set(shot.text), set(LANGUAGES))

    def test_prompt_shape(self):
        prompt = build_prompt("toba_batak", "Naeng muruk tu Indosat!", self.shots)
        lines = prompt.split("\n")
        self.assertEqual(lines[0], "Translate the following sentences from Toba Batak to English.")
        self.assertEqual(lines[2], f"Toba Batak: {self.shots[0].text['toba_batak']}")
        self.assertEqual(lines[3], f"English: {self.shots[0].text['english']}")
        self.assertEqual(lines[-2:], ["Toba Batak: Naeng muruk tu Indosat!", "English:"])
        self.assertEqual(sum(line.startswith("English: ") for line in lines), len(self.shots))

    def test_every_language_has_a_name(self):
        self.assertEqual(set(LANGUAGE_NAMES), set(LANGUAGES))

    def test_rejects_multi_line_source(self):
        with self.assertRaises(ValueError):
            build_prompt("balinese", "one\ntwo", self.shots)


class FirstLineTests(unittest.TestCase):
    def test_takes_the_first_line_stripped(self):
        t = first_line(" I never feared failure.\n\nBalinese: ...")
        self.assertEqual((t.text, t.stopped), ("I never feared failure.", True))

    def test_marks_unfinished_lines(self):
        self.assertFalse(first_line(" and so on and so on").stopped)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch")
class MappedEmbeddingTests(unittest.TestCase):
    """The Mac loader's memory-mapped per-layer embeddings (neighbor.translation.load_mapped)."""

    def test_memory_map_reads_the_same_values_as_safetensors(self):
        import torch
        from safetensors.torch import load_file, save_file
        from neighbor.translation import _memory_mapped

        tensors = {"a": torch.randn(3, 5).to(torch.bfloat16), "b": torch.randn(7, 4).to(torch.bfloat16)}
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "t.safetensors")
            save_file(tensors, path)
            for name, value in load_file(path).items():
                self.assertTrue(torch.equal(_memory_mapped(path, name), value), name)

    def test_lookup_matches_gemma_scaled_embedding(self):
        import torch
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextScaledWordEmbedding
        from neighbor.translation import _MappedEmbedding

        reference = Gemma4TextScaledWordEmbedding(50, 8, padding_idx=0, embed_scale=16.0).to(torch.bfloat16)
        mapped = _MappedEmbedding(reference.weight.detach().clone(), 16.0)
        ids = torch.tensor([[1, 4, 49], [0, 7, 7]])
        self.assertTrue(torch.equal(mapped(ids), reference(ids)))


class JobTests(unittest.TestCase):
    variants = [
        {"language": lang, "id": str(i), "split": "test", "label": "neutral",
         "original": f"o{i}", "indonesian": f"i{i}", "english": f"e{i}"}
        for lang in ("balinese", "ngaju") for i in range(3)
    ]

    def test_three_versions_per_sentence(self):
        result = jobs(self.variants)
        self.assertEqual(len(result), 6 * len(CONDITIONS))
        self.assertEqual([j["source"] for j in result[:3]], ["o0", "i0", "e0"])

    def test_pilot_keeps_the_first_sentences_of_each_language(self):
        result = jobs(self.variants, pilot=2)
        self.assertEqual({(j["language"], j["id"]) for j in result},
                         {("balinese", "0"), ("balinese", "1"), ("ngaju", "0"), ("ngaju", "1")})

    def test_sentence_jobs_cover_usable_sentences_except_the_shots(self):
        from rq3.translate import sentence_jobs

        shots = {s.id for s in load_few_shot()}
        result = sentence_jobs(["ngaju"], shots)
        usable = {str(r.id) for r in load_sentences(languages=("ngaju", "english"))}
        self.assertEqual({j["id"] for j in result}, usable - {str(i) for i in shots})
        self.assertEqual({j["condition"] for j in result}, {"original"})
        self.assertEqual(len(sentence_jobs(["ngaju", "balinese"], shots, pilot=3)), 6)

    def test_copy_originals_keeps_only_wanted_original_rows(self):
        from rq3.translate import copy_originals

        rows = jobs(self.variants)
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "rq3.csv", Path(tmp) / "all.csv"
            with open(source, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows({**job, "translation": "x", "stopped": 1} for job in rows)
            wanted = {("ngaju", "1", "original"), ("ngaju", "2", "original"), ("ngaju", "9", "original")}
            self.assertEqual(copy_originals(source, out, wanted), 2)
            self.assertEqual(already_done(out), wanted - {("ngaju", "9", "original")})
            self.assertEqual(copy_originals(source, out, wanted), 0)   # never overwrites

    def test_resume_reads_finished_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            self.assertEqual(already_done(path), set())
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow({**jobs(self.variants)[0], "translation": "x", "stopped": 1})
            self.assertEqual(already_done(path), {key(jobs(self.variants)[0])})


class ModelTests(unittest.TestCase):
    def test_every_model_is_pinned_and_gemma_stays_the_default(self):
        from neighbor.translation import DEFAULT_MODEL, MODEL, MODELS, REVISION

        self.assertEqual(MODELS[DEFAULT_MODEL], (MODEL, REVISION))
        self.assertEqual(MODEL, "google/gemma-4-E4B")
        for model_id, revision in MODELS.values():
            self.assertRegex(revision, r"^[0-9a-f]{40}$")

    def test_unknown_model_is_refused_before_loading_anything(self):
        from neighbor.translation import Translator

        with self.assertRaises(ValueError):
            Translator(model="no-such-model")

    def test_second_model_writes_to_its_own_folder(self):
        from rq3 import results_dir
        from rq3.translate import output_paths

        main, qwen = output_paths(), output_paths("qwen3-4b")
        self.assertEqual(main[0], Path("results/rq3/translations.csv"))
        self.assertEqual(qwen[0], results_dir("qwen3-4b") / "translations.csv")
        self.assertTrue(set(main).isdisjoint(qwen))


if __name__ == "__main__":
    unittest.main()
