import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from augmentation.batch import main
from augmentation.pipeline import Corruption, Source, iter_processed


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="genimage-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.split = self.base / "input" / "arbitrary-generator-folder" / "val"
        for label in ("ai", "nature"):
            directory = self.split / label / "nested"
            directory.mkdir(parents=True)
            for name in ("same.JPG", "same.png"):
                with Image.new("RGB", (64, 48), (40, 100, 160)) as image:
                    image.save(directory / name)
        self.source = Source("SD_v1.4", "val", self.split)

    def snapshot(self):
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.split.rglob("*") if p.is_file() and not p.is_symlink()}

    def process(self, config, **kwargs):
        records = []
        for result in iter_processed([self.source], config, **kwargs):
            records.append((result.sample.image_id, result.sample.label, result.status,
                            result.sha256, result.image.tobytes() if result.image else None))
            if result.image:
                result.image.close()
        return records

    def invoke(self, *extra, report="report.jsonl"):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(["--source", f"SD_v1.4={self.split}", "--split", "val",
                         "--report", str(self.base / report), *extra])

    def read_report(self, name="report.jsonl"):
        return [json.loads(line) for line in (self.base / name).read_text().splitlines()]

    def test_labels_ids_hashes_order_and_input_preservation(self):
        before = self.snapshot()
        for config in (Corruption(), Corruption("jpeg", quality=30),
                       Corruption("resolution", size=(16, 12)), Corruption("blur", sigma=2)):
            records = self.process(config)
            self.assertEqual(4, len(records))
            self.assertEqual(["ai", "ai", "nature", "nature"], [r[1] for r in records])
            self.assertTrue(all(r[0].startswith("SD_v1.4/val/") and r[2] == "ok" for r in records))
            self.assertEqual(records, self.process(config))
            for record in records:
                path = self.split / record[0].split("/", 2)[2]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record[3])
        self.assertEqual(before, self.snapshot())

    def test_clean_pairs_with_corruption_and_generator_identity(self):
        clean = self.process(Corruption())
        blurred = self.process(Corruption("blur"))
        self.assertEqual([r[:4] for r in clean], [r[:4] for r in blurred])
        other = self.base / "other"
        for label in ("ai", "nature"):
            (other / label).mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(other / "ai" / "x.png")
        results = list(iter_processed([self.source, Source("ADM", "val", other)], Corruption()))
        self.assertEqual("ADM/val/ai/x.png", results[0].sample.image_id)
        for result in results:
            if result.image:
                result.image.close()

    def test_errors_unsupported_links_and_limit(self):
        (self.split / "ai" / "a.jpg").write_bytes(b"broken")
        (self.split / "ai" / "b.txt").write_text("unsupported")
        (self.split / "ai" / "c.png").symlink_to(self.split / "nature" / "nested" / "same.png")
        records = self.process(Corruption(), limit=3)
        self.assertEqual(["error", "skipped_unsupported", "skipped_symlink"], [r[2] for r in records])
        self.assertIsNotNone(records[0][3])
        self.assertEqual(7, len(self.process(Corruption())))

    def test_mode_conversion_and_multiframe_policy(self):
        Image.new("L", (10, 10)).save(self.split / "ai" / "gray.png")
        Image.new("RGBA", (10, 10)).save(self.split / "ai" / "alpha.png")
        first, second = Image.new("RGB", (10, 10), "red"), Image.new("RGB", (10, 10), "blue")
        first.save(self.split / "ai" / "multi.tiff", save_all=True, append_images=[second])
        first.save(self.split / "ai" / "disguised.png", format="GIF")
        results = list(iter_processed([self.source], Corruption()))
        statuses = {r.sample.path.name: r.status for r in results}
        self.assertEqual("skipped_multiframe", statuses["multi.tiff"])
        self.assertEqual("skipped_unsupported", statuses["disguised.png"])
        for result in results:
            if result.image:
                self.assertEqual("RGB", result.image.mode)
                result.image.close()

    def test_small_input_reduction_failure_is_recorded(self):
        records = self.process(Corruption("resolution"))
        self.assertEqual(["error"] * 4, [r[2] for r in records])

    def test_source_and_config_validation(self):
        for name in ("../escape", "", "a/b"):
            with self.assertRaises(ValueError):
                Source(name, "val", self.split)
        with self.assertRaises(ValueError):
            Source("ADM", "val", self.base)
        with self.assertRaises(ValueError):
            list(iter_processed([self.source, self.source], Corruption()))
        for config in ({"name": "bad"}, {"name": "jpeg", "quality": 0},
                       {"name": "blur", "sigma": -1}, {"name": "resolution", "size": 0}):
            with self.assertRaises(ValueError):
                Corruption(**config)
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                list(iter_processed([self.source], Corruption(), limit=limit))

    def test_cli_no_export_metadata_and_no_overwrite(self):
        before = self.snapshot()
        self.assertEqual(0, self.invoke("--corruption", "jpeg", "--quality", "30"))
        records = self.read_report()
        self.assertEqual({"quality": 30, "subsampling": 2}, records[0]["parameters"])
        self.assertIn("jpeg_codec", records[0])
        self.assertEqual(4, records[-1]["attempted"])
        self.assertTrue(all(r["output_path"] is None for r in records[1:-1]))
        self.assertEqual(before, self.snapshot())
        saved = (self.base / "report.jsonl").read_bytes()
        self.assertEqual(2, self.invoke())
        self.assertEqual(saved, (self.base / "report.jsonl").read_bytes())

    def test_cli_export_collision_and_source_protection(self):
        before = self.snapshot()
        output = self.base / "export"
        self.assertEqual(0, self.invoke("--output-dir", str(output)))
        exports = list(output.rglob("*.png"))
        self.assertEqual(4, len(exports))
        self.assertEqual({"same.JPG.png", "same.png.png"}, {p.name for p in exports})
        self.assertEqual(1, self.invoke("--output-dir", str(output), report="second.jsonl"))
        self.assertEqual({"error_export": 4}, self.read_report("second.jsonl")[-1]["counts"])
        self.assertEqual(2, self.invoke("--output-dir", str(self.split)))
        self.assertEqual(2, self.invoke("--output-dir", str(self.base)))
        self.assertEqual(2, self.invoke(report="input/arbitrary-generator-folder/val/report.jsonl"))
        self.assertEqual(before, self.snapshot())

    def test_cli_default_bound_explicit_all_and_error_summary(self):
        for i in range(10):
            Image.new("RGB", (2, 2)).save(self.split / "ai" / f"{i}.png")
        self.assertEqual(0, self.invoke())
        self.assertEqual(8, self.read_report()[-1]["attempted"])
        self.assertEqual(0, self.invoke("--all", report="all.jsonl"))
        self.assertEqual(14, self.read_report("all.jsonl")[-1]["attempted"])
        (self.split / "ai" / "!broken.png").write_bytes(b"bad")
        self.assertEqual(1, self.invoke("--limit", "1", report="error.jsonl"))
        self.assertEqual({"error": 1}, self.read_report("error.jsonl")[-1]["counts"])

    def test_empty_split_and_directory_symlink(self):
        empty = self.base / "empty"
        for label in ("ai", "nature"):
            (empty / label).mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(["--source", f"ADM={empty}", "--split", "test",
                         "--report", str(self.base / "empty.jsonl")])
        self.assertEqual(1, code)
        self.assertEqual(0, self.read_report("empty.jsonl")[-1]["attempted"])
        (self.split / "ai" / "linked-dir").symlink_to(self.split / "nature", target_is_directory=True)
        records = self.process(Corruption())
        self.assertEqual(5, len(records))
        self.assertEqual("skipped_symlink", records[0][2])

    def test_decompression_warning_is_a_recorded_error(self):
        from unittest.mock import patch
        with patch.object(Image, "MAX_IMAGE_PIXELS", 2000):
            records = self.process(Corruption())
        self.assertTrue(all(r[2] == "error" for r in records))

    def test_cli_does_not_follow_output_parent_symlink(self):
        outside = self.base / "outside"
        outside.mkdir()
        output = self.base / "export"
        output.mkdir()
        (output / "SD_v1.4").symlink_to(outside, target_is_directory=True)
        self.assertEqual(1, self.invoke("--output-dir", str(output)))
        self.assertEqual([], list(outside.iterdir()))

    def test_cli_entry_point_and_smoke_import_has_no_side_effects(self):
        repo = Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable, "-B", "-m", "augmentation.batch", "--source",
                        f"SD_v1.4={self.split}", "--split", "val", "--limit", "2",
                        "--report", str(self.base / "subprocess.jsonl")], cwd=repo,
                       capture_output=True, text=True, check=True)
        self.assertEqual(2, self.read_report("subprocess.jsonl")[-1]["attempted"])
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); import augmentation.test_augmentations",
                        str(repo)], cwd=self.base, check=True)
        self.assertFalse((self.base / "original.png").exists())


if __name__ == "__main__":
    unittest.main()
