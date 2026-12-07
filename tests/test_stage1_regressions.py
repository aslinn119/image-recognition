"""第一阶段审查问题的回归验证，使用标准库unittest运行。"""

from contextlib import redirect_stdout
from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from image_retrieval.features import extract_features, load_features, save_features


class StageOneRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
        cls.sample = ROOT / "tests/fixtures/book_cover.jpg"
        cls.features = extract_features(cls.sample, cls.config)

    def test_fixture_is_available_and_has_valid_features(self):
        self.assertTrue(self.sample.is_file())
        f = self.features
        self.assertEqual(f.status, "ok")
        self.assertGreater(len(f.keypoints), 0)
        self.assertEqual(f.descriptors.shape, (len(f.keypoints), 128))
        self.assertEqual(f.keypoints.dtype, np.float32)
        self.assertTrue(np.isfinite(f.keypoints).all())
        self.assertTrue(np.isfinite(f.descriptors).all())
        width, height = f.processed_size
        self.assertTrue(((f.keypoints[:, 0] >= 0) & (f.keypoints[:, 0] < width)).all())
        self.assertTrue(((f.keypoints[:, 1] >= 0) & (f.keypoints[:, 1] < height)).all())
        self.assertAlmostEqual(f.scale_x, width / f.original_size[0])
        self.assertAlmostEqual(f.scale_y, height / f.original_size[1])

    def test_roundtrip_preserves_exact_filename_and_data(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "cache") as folder:
            for filename in ("normal.npz", "UPPER.NPZ", "MiXeD.NpZ"):
                with self.subTest(filename=filename):
                    path = Path(folder) / filename
                    save_features(self.features, path)
                    self.assertTrue(path.is_file())
                    self.assertFalse(Path(str(path) + ".npz").exists())
                    loaded = load_features(path)
                    np.testing.assert_array_equal(loaded.keypoints, self.features.keypoints)
                    np.testing.assert_array_equal(loaded.descriptors, self.features.descriptors)
                    self.assertEqual(loaded.extraction_config, self.features.extraction_config)
                    self.assertEqual(loaded.relative_path, self.features.relative_path)
                    self.assertEqual(loaded.processed_size, self.features.processed_size)

    def test_failed_normal_sample_must_fail_the_smoke_script(self):
        spec = importlib.util.spec_from_file_location("stage1_smoke", ROOT / "tests/test_features.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        failed = replace(
            self.features, status="read_error", message="模拟缺失样例",
            keypoints=np.empty((0, 2), np.float32),
            descriptors=np.empty((0, 128), np.float32),
        )
        with patch.object(module, "extract_features", return_value=failed):
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(AssertionError):
                    module.main()

    def test_bad_cache_version_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "cache") as folder:
            path = Path(folder) / "version.npz"
            save_features(self.features, path)
            with np.load(path, allow_pickle=False) as data:
                fields = {name: data[name] for name in data.files}
            fields["schema_version"] = np.int32(999)
            np.savez_compressed(path, **fields)
            with self.assertRaises(ValueError):
                load_features(path)

    def test_smoke_script_runs_from_another_directory(self):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", str(ROOT / "tests/test_features.py")],
            cwd=ROOT.parent, capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
