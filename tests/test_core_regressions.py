"""A核心功能的词典边界与完整索引失效回归检查。"""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval.build_index import build_index, save_index, load_index
from image_retrieval.features import extract_features
from image_retrieval.vocabulary import train_vocabulary, sample_descriptors


class CoreRegressions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "cache")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.gallery = self.base / "gallery"
        self.gallery.mkdir()
        self.sample = ROOT / "tests/fixtures/book_cover.jpg"
        shutil.copyfile(self.sample, self.gallery / "valid.jpg")
        self.config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
        self.config["paths"]["cache"] = (self.base / "features").relative_to(ROOT).as_posix()
        self.config["vocabulary"]["size"] = 8
        self.config["vocabulary"]["max_descriptors_per_image"] = 32

    def build_and_save(self):
        with redirect_stdout(io.StringIO()):
            index = build_index(self.gallery, self.config)
            save_index(index, self.base / "index")
        return index

    def test_single_descriptor_one_word(self):
        feature = extract_features(self.sample, self.config)
        feature = replace(feature, keypoints=feature.keypoints[:1], descriptors=feature.descriptors[:1])
        self.config["vocabulary"]["size"] = 1
        self.config["vocabulary"]["max_descriptors_per_image"] = 1
        with redirect_stdout(io.StringIO()):
            vocabulary = train_vocabulary([feature], self.config)
        self.assertEqual(vocabulary.shape, (1, 128))
        self.assertEqual(vocabulary.dtype, np.float32)
        np.testing.assert_array_equal(vocabulary, feature.descriptors)

    def test_training_is_repeatable_with_reordered_inputs(self):
        feature = extract_features(self.sample, self.config)
        other = replace(feature, image_id="another_image")
        with redirect_stdout(io.StringIO()):
            samples1 = sample_descriptors([feature, other], self.config)
            samples2 = sample_descriptors([other, feature], self.config)
            first = train_vocabulary([feature, other], self.config)
            second = train_vocabulary([other, feature], self.config)
        np.testing.assert_array_equal(samples1, samples2)
        np.testing.assert_array_equal(first, second)

    def create_skipped_image(self, kind):
        path = self.gallery / "skipped.png"
        if kind == "blank":
            cv2.imencode(".png", np.full((120, 180, 3), 255, np.uint8))[1].tofile(str(path))
        else:
            path.write_bytes(b"broken image")
        return path

    def test_unchanged_skipped_images_allow_loading(self):
        self.create_skipped_image("blank")
        (self.gallery / "broken.jpg").write_bytes(b"broken")
        index = self.build_and_save()
        self.assertEqual(len(index.entries), 1)
        self.assertEqual(len(index.metadata["source_hashes"]), 3)
        with redirect_stdout(io.StringIO()):
            loaded = load_index(self.base / "index")
        np.testing.assert_array_equal(index.counts, loaded.counts)

    def assert_repaired_image_invalidates(self, kind):
        path = self.create_skipped_image(kind)
        index = self.build_and_save()
        self.assertEqual(len(index.entries), 1)
        shutil.copyfile(self.sample, path)
        with self.assertRaisesRegex(ValueError, "重新建库"):
            load_index(self.base / "index")
        # 重建后修复的图片实际进入有效清单，并能保存再加载。
        rebuilt = self.build_and_save()
        self.assertEqual(len(rebuilt.entries), 2)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(len(load_index(self.base / "index").entries), 2)

    def test_repaired_blank_image_invalidates_index(self):
        self.assert_repaired_image_invalidates("blank")

    def test_repaired_broken_image_invalidates_index(self):
        self.assert_repaired_image_invalidates("broken")


if __name__ == "__main__":
    unittest.main()
