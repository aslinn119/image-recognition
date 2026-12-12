"""B模块与A完整索引对接及审查问题的回归验证。"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_retrieval import app, baseline, retrieval
from image_retrieval.build_index import build_index
from image_retrieval.contracts import SearchResult


class SearchControls(unittest.TestCase):
    def test_enhanced_toggle(self):
        from streamlit.testing.v1 import AppTest

        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        for name, first in (("formal", None), ("adaptive", 20)):
            with self.subTest(name=name), patch.object(app, "_show_results") as show:
                ui = AppTest.from_file(str(ROOT / "scripts" / f"{name}_app.py")).run()
                self.assertTrue(ui.checkbox(key="robust").value)
                ui.checkbox(key="mutual").uncheck().run()
                for on in (False, True, False):
                    ui.checkbox(key="robust").set_value(on).run()
                    self.assertFalse(ui.exception)
                    cfg = show.call_args.args[2]
                    v = cfg["verification"]
                    self.assertEqual(v["retry_weak"], on)
                    self.assertEqual(v["reuse_gallery_features"], on)
                    self.assertEqual(v["workers"], 4 if on else 1)
                    self.assertEqual(v.get("notice_min_inliers"), 12 if on else None)
                    self.assertFalse(v["mutual_nearest"])
                    self.assertEqual(v.get("first_pass"), first)
                    self.assertEqual(cfg["retrieval"]["candidate_count"], 25)


class BRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT / "cache")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
        cls.config["paths"]["cache"] = (cls.base / "index_cache").relative_to(ROOT).as_posix()
        cls.config["vocabulary"]["size"] = 16
        with redirect_stdout(io.StringIO()):
            cls.index = build_index("data/gallery", cls.config)
        cls.model = retrieval.build_retrieval_model(cls.index, cls.config)
        cls.db_feats = baseline._load_gallery_features(
            [{"image_id": entry.image_id, "relative_path": entry.relative_path} for entry in cls.index.entries],
            cls.config, cls.base / "baseline_cache", True,
        )[0]

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "query.jpg"
        shutil.copyfile(ROOT / "tests/fixtures/book_cover.jpg", self.path)
        self.rel = self.path.relative_to(ROOT).as_posix()
        self.cache = Path(self.folder.name) / "features"

    def blank(self):
        cv2.imencode(".png", np.full((100, 150, 3), 255, np.uint8))[1].tofile(str(self.path))

    def test_cache_invalidates_changed_content_and_reuses_unchanged(self):
        first = baseline._get_features(self.rel, self.config, self.cache, True)
        self.assertEqual(first.status, "ok")
        with patch("image_retrieval.build_index.extract_features", side_effect=AssertionError("不应再次提取")):
            self.assertEqual(baseline._get_features(self.rel, self.config, self.cache, True).status, "ok")
        self.blank()
        self.assertEqual(baseline._get_features(self.rel, self.config, self.cache, True).status, "no_features")

    def test_cached_read_error_recovers_after_repair(self):
        self.path.write_bytes(b"broken image")
        self.assertEqual(baseline._get_features(self.rel, self.config, self.cache, True).status, "read_error")
        shutil.copyfile(ROOT / "tests/fixtures/book_cover.jpg", self.path)
        self.assertEqual(baseline._get_features(self.rel, self.config, self.cache, True).status, "ok")

    def test_missing_queries_are_bad_for_both_methods(self):
        self.path.unlink()
        methods = [lambda q: retrieval.search(q, self.index, self.model, self.config),
                   lambda q: baseline.baseline_search(q, self.db_feats, self.config)[0]]
        for method in methods:
            with self.subTest(method=method):
                result = method(self.rel)
                self.assertEqual(result.query_status, "read_error")
                summary, rows = baseline._eval_queries("test", [{"query_id": "q", "relative_path": self.rel}],
                    {"q": {self.index.entries[0].image_id}}, 0, method)
                self.assertEqual(summary["num_bad_queries"], 1)
                self.assertEqual(summary["num_pos_queries"], 0)
                self.assertEqual(rows[0]["status"], "read_error")

    def test_status_is_independent_of_message_wording(self):
        summary, rows = baseline._eval_queries("test", [{"query_id": "q", "relative_path": self.rel}],
            {}, 0, lambda q: SearchResult([], message="不同的错误提示", query_status="read_error"))
        self.assertEqual(summary["num_bad_queries"], 1)
        self.assertEqual(rows[0]["status"], "read_error")

    def test_no_features_positive_query_counts_as_a_miss(self):
        self.blank()
        summary, _ = baseline._eval_queries("test", [{"query_id": "q", "relative_path": self.rel}],
            {"q": {self.index.entries[0].image_id}}, 0,
            lambda q: retrieval.search(q, self.index, self.model, self.config))
        self.assertEqual(summary["num_bad_queries"], 0)
        self.assertEqual(summary["num_pos_queries"], 1)
        self.assertEqual(float(summary["top1_accuracy"]), 0.0)

    def test_unexecuted_query_is_not_silently_evaluated(self):
        with self.assertRaises(ValueError):
            baseline._eval_queries("test", [{"query_id": "q", "relative_path": self.rel}], {}, 0,
                                   lambda q: SearchResult([], message="图库为空"))

    def test_failed_reload_clears_previous_gallery_and_results(self):
        fake = SimpleNamespace(session_state={"gallery": (self.index, self.model), "last_search": {}, "index_ms": 1},
                               error=lambda text: None, warning=lambda text: None)
        with patch.object(app, "st", fake), patch.object(app, "_open_gallery", side_effect=ValueError("索引失效")):
            app._load_gallery(self.base, self.config, False)
        self.assertNotIn("gallery", fake.session_state)
        self.assertNotIn("last_search", fake.session_state)
        self.assertNotIn("index_ms", fake.session_state)

    def test_bow_model_roundtrip_and_self_exclusion(self):
        retrieval.save_retrieval_model(self.model, self.base / "model")
        loaded = retrieval.load_retrieval_model(self.base / "model")
        result = retrieval.search(self.index.entries[0].relative_path, self.index, loaded, self.config)
        self.assertEqual(result.query_status, "ok")
        self.assertGreater(len(result.candidates), 0)
        self.assertNotIn(self.index.entries[0].image_id, [c.image_id for c in result.candidates])
        np.testing.assert_array_equal(loaded.gallery_vectors, self.model.gallery_vectors)


if __name__ == "__main__":
    unittest.main()
