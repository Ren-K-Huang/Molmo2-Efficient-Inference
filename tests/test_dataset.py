"""CPU-only tests for exact historical manifest reconstruction."""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from molmo2_efficiency._integrity import digest, hashfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_textvqa", ROOT / "scripts" / "prepare_textvqa.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def save_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class ExactDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.images = cls.root / "images"
        cls.images.mkdir()
        cls.historical_root = r"D:\historical\images"
        official, dev, hold = [], [], []
        for i in range(5000):
            iid = f"image_{i // 2:04d}"
            answers = ["Blue", "red", "green", "Blue", "red", "red", "Blue", "Blue", "red", "red"]
            annotation = dict(question_id=30000 + i, image_id=iid,
                              question=f"What is label {i}?", answers=answers, set_name="val")
            official.append(annotation)
            if i >= 1200:
                continue
            filename = iid + ".jpg"
            if not (cls.images / filename).exists():
                (cls.images / filename).write_bytes(("synthetic bytes " + iid).encode())
            qid = f"None::{i}" if i < 200 else str(30000 + i)
            r = dict(question_id=qid, image_id=iid, question=annotation["question"], answers=answers[:])
            if i < 200:
                # Legacy IDs and genuinely different spacing/case/order.
                r["question"] = annotation["question"].upper() + " "
                r["answers"] = [a.lower() for a in reversed(answers)]
                if i % 2 == 0:
                    r["official_question_id"] = str(30000 + i)
            r.update(split="val", image_path=cls.historical_root + "\\" + filename)
            (dev if i < 200 else hold).append(r)
        cls.dev, cls.hold = dev, hold
        cls.dev_path, cls.hold_path = (cls.root / n for n in prep.NAMES)
        cls.dev_path.write_bytes(prep.encode_rows(dev))
        cls.hold_path.write_bytes(prep.encode_rows(hold))
        cls.official = cls.root / "TextVQA_0.5.1_val.json"
        save_json(cls.official, {"data": official})
        shuffled = hold[:]
        random.Random(20261224 + 600).shuffle(shuffled)
        def hashes(rows):
            return {r["image_id"]: hashfile(cls.images / (r["image_id"] + ".jpg")) for r in rows}
        d_hashes = hashes(dev)
        cls.ref = dict(dev_rows=[dict(qid=r["question_id"], image=r["image_id"]) for r in dev],
                       dev_image_sha=d_hashes)
        cls.lock = dict(historical_settings=dict(manifest=hashfile(cls.dev_path), images=digest(d_hashes)),
                        cohort=dict(manifest_sha=hashfile(cls.hold_path),
                                    qaids=[r["question_id"] for r in shuffled[500:]],
                                    images=digest(hashes(shuffled[500:]))),
                        first500_order_sha=digest([r["question_id"] for r in shuffled[:500]]))
        cls.recipe = cls.root / "recipe.json"
        cls.args = dict(annotations=cls.official, image_root=cls.images, recipe=cls.recipe)
        with patch.object(prep, "pins", return_value=(cls.lock, cls.ref)):
            prep.export_recipe(SimpleNamespace(**cls.args, dev_manifest=cls.dev_path,
                holdout_manifest=cls.hold_path, historical_image_root=cls.historical_root))

    def prepare(self, output, **changes):
        args = dict(self.args, output_dir=output)
        args.update(changes)
        with patch.object(prep, "pins", return_value=(self.lock, self.ref)):
            prep.prepare(SimpleNamespace(**args))

    def test_roundtrip_exact_bytes_and_idempotence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.prepare(root)
            self.prepare(root)
            self.assertEqual((root / prep.NAMES[0]).read_bytes(), self.dev_path.read_bytes())
            self.assertEqual((root / prep.NAMES[1]).read_bytes(), self.hold_path.read_bytes())
            audit = prep.read_json(root / "dataset_audit.json")
            self.assertEqual((audit["dev_qa"], audit["evaluated_qa"], audit["holdout_pool_qa"]), (200, 500, 1000))

    def test_recipe_tampered_order_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            recipe = prep.read_json(self.recipe)
            rows = recipe["entries"][prep.NAMES[1]]
            rows[0], rows[1] = rows[1], rows[0]
            save_json(root / "bad.json", recipe)
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                self.prepare(root / "out", recipe=root / "bad.json")
            self.assertFalse((root / "out").exists())

    def test_modified_annotation_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ann = prep.read_json(self.official)
            ann["data"][201]["question"] += " altered"
            save_json(root / "bad.json", ann)
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                self.prepare(root / "out", annotations=root / "bad.json")
            self.assertFalse((root / "out").exists())

    def test_modified_image_fails_closed(self):
        path = self.images / "image_0000.jpg"
        original = path.read_bytes()
        try:
            path.write_bytes(b"changed")
            with tempfile.TemporaryDirectory() as d:
                root = Path(d) / "out"
                with self.assertRaisesRegex(ValueError, "Dev image bytes differ"):
                    self.prepare(root)
                self.assertFalse(root.exists())
        finally:
            path.write_bytes(original)

    def test_reject_nonoriginal_export(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.jsonl"
            bad.write_bytes(self.dev_path.read_bytes() + b"\n")
            with patch.object(prep, "pins", return_value=(self.lock, self.ref)):
                with self.assertRaisesRegex(ValueError, "Not the pinned original"):
                    prep.export_recipe(SimpleNamespace(**self.args, dev_manifest=bad,
                        holdout_manifest=self.hold_path, historical_image_root=self.historical_root))

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / prep.NAMES[1]).write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                self.prepare(root)
            self.assertEqual((root / prep.NAMES[1]).read_bytes(), b"existing")
            self.assertFalse((root / prep.NAMES[0]).exists())

    def test_reject_invalid_legacy_mapping(self):
        with self.assertRaisesRegex(ValueError, "alter annotation meaning"):
            prep.apply_edits("Hello", [[0, 5, "other"]])
        with self.assertRaisesRegex(ValueError, "Historical root differs"):
            prep.path_parts(self.dev[0], r"D:\wrong")

    def test_windows_path_relocation(self):
        from molmo2_efficiency.benchmark.cohort import image_paths
        rows = list(image_paths(self.dev[:2], self.images))
        self.assertTrue(all(Path(r["image_path"]).is_file() for r in rows))
        self.assertEqual(Path(rows[0]["image_path"]), self.images / "image_0000.jpg")

    def test_shipped_dev_and_holdout_ids_match_pins(self):
        lock, ref = prep.pins()
        dev = prep.read_json(ROOT / "manifests" / "dev_200_qids.json")
        hold = prep.read_json(ROOT / "manifests" / "holdout_500_qids.json")
        self.assertEqual(dev["rows"], [dict(qid=r["qid"], image_id=r["image"]) for r in ref["dev_rows"]])
        self.assertEqual(dev["manifest_sha256"], lock["historical_settings"]["manifest"])
        self.assertEqual(hold["qaids"], lock["cohort"]["qaids"])
        self.assertEqual(hold["original_holdout_1000_manifest_sha256"], lock["cohort"]["manifest_sha"])


if __name__ == "__main__":
    unittest.main()
