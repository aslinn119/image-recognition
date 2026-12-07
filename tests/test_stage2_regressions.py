"""独立构造小图库，验证缓存真正复用以及失效重建。"""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval import build_index as module


class StageTwoRegressions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "cache")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.gallery = self.base / "gallery"
        self.gallery.mkdir()
        self.image = self.gallery / "书封.JPG"
        shutil.copyfile(ROOT / "tests/fixtures/book_cover.jpg", self.image)
        self.cache = self.base / "features"
        self.config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))

    def run_batch(self):
        with redirect_stdout(io.StringIO()):
            return module.batch_extract_features(self.gallery, self.config, self.cache)

    def write_blank(self, path):
        cv2.imencode(".png", np.full((120, 180, 3), 255, np.uint8))[1].tofile(str(path))

    def test_cache_hit_does_not_extract_again(self):
        first, entries, logs, mapping = self.run_batch()
        self.assertEqual(logs[0]["source"], "extract")
        with patch.object(module, "extract_features", side_effect=AssertionError("缓存命中不应重新提取")):
            second, again, logs, mapping_again = self.run_batch()
        self.assertEqual(logs[0]["source"], "cache")
        self.assertEqual(entries, again)
        self.assertEqual(mapping, mapping_again)
        np.testing.assert_array_equal(first[0].descriptors, second[0].descriptors)

    def test_image_content_change_invalidates_cache(self):
        self.run_batch()
        self.write_blank(self.image)
        features, entries, logs, mapping = self.run_batch()
        self.assertEqual(logs[0]["source"], "extract")
        self.assertEqual(logs[0]["status"], "no_features")
        self.assertEqual((features, entries, mapping), ([], [], {}))
        self.assertEqual(self.run_batch()[2][0]["source"], "cache")

    def test_feature_config_change_invalidates_cache(self):
        self.run_batch()
        self.config["features"]["max_features"] = 100
        features, _, logs, _ = self.run_batch()
        self.assertEqual(logs[0]["source"], "extract")
        self.assertEqual(features[0].extraction_config["max_features"], 100)
        self.assertEqual(self.run_batch()[2][0]["source"], "cache")

    def test_algorithm_version_change_invalidates_cache(self):
        self.run_batch()
        with patch.object(module, "FEATURE_CACHE_VERSION", module.FEATURE_CACHE_VERSION + 1):
            self.assertEqual(self.run_batch()[2][0]["source"], "extract")
            self.assertEqual(self.run_batch()[2][0]["source"], "cache")

    def test_corrupt_cache_or_metadata_is_rebuilt(self):
        self.run_batch()
        path = module.get_cache_path(self.image, self.cache)
        for target in (path, path.with_suffix(".json")):
            with self.subTest(target=target.name):
                target.write_bytes(b"corrupt content")
                self.assertEqual(self.run_batch()[2][0]["source"], "extract")
                self.assertEqual(self.run_batch()[2][0]["source"], "cache")

    def test_scan_and_filter_and_utf8_csv(self):
        self.write_blank(self.gallery / "blank.png")
        (self.gallery / "bad.jpg").write_bytes(b"not a photo")
        (self.gallery / "notes.txt").write_text("ignore", encoding="utf-8")
        features, entries, logs, mapping = self.run_batch()
        ids = [item["image_id"] for item in logs]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(logs), 3)
        self.assertEqual(len(features), 1)
        self.assertEqual(len(entries), 1)
        self.assertEqual(set(mapping), {entries[0].image_id})
        summary = module.summarize_build(logs)
        self.assertEqual((summary["valid_images"], summary["no_features_images"], summary["read_error_images"]), (1, 1, 1))
        manifest = self.base / "gallery.csv"
        log_path = self.base / "log.csv"
        module.save_gallery_manifest(entries, manifest)
        module.save_build_log(logs, log_path)
        with manifest.open(encoding="utf-8", newline="") as handle:
            self.assertEqual(list(csv.DictReader(handle))[0]["image_id"], entries[0].image_id)
        with log_path.open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)

    def test_changed_during_extraction_never_maps_old_cache(self):
        self.run_batch()
        original = module.extract_features
        self.config["features"]["max_features"] = 200

        def changing_image(path, config):
            features = original(path, config)
            self.write_blank(self.image)
            return features

        with patch.object(module, "extract_features", side_effect=changing_image):
            features, entries, logs, mapping = self.run_batch()
        self.assertEqual((features, entries, mapping), ([], [], {}))
        self.assertEqual(logs[0]["status"], "read_error")
        self.assertFalse(module.get_cache_path(self.image, self.cache).exists())

    def test_empty_gallery(self):
        self.image.unlink()
        self.assertEqual(self.run_batch(), ([], [], [], {}))
        self.assertEqual(module.summarize_build([])["total_images"], 0)


if __name__ == "__main__":
    unittest.main()
