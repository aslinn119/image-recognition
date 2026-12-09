import unittest
from types import SimpleNamespace as Item
from unittest.mock import patch

import numpy as np

from image_retrieval.robust import enhance_gray, retry_weak
from image_retrieval.verification import _spread_matches


class RobustTests(unittest.TestCase):
    def test_dark_gain_preserves_geometry(self):
        source = np.full((30, 40), 50, dtype=np.uint8)
        out = enhance_gray(source)
        self.assertEqual(source.shape, out.shape)
        self.assertTrue((out > source).all())
        self.assertTrue((source == 50).all())

    def test_spread_selects_distinct_cells(self):
        query = Item(processed_size=(80, 80), keypoints=[(1, 1), (2, 2), (75, 75)])
        matches = [Item(queryIdx=i, distance=i) for i in range(3)]
        self.assertEqual(_spread_matches(matches, query, 2), [matches[0], matches[2]])
        self.assertEqual(_spread_matches([], query), [])

    @patch("image_retrieval.robust._search_with_features")
    def test_skip_strong_and_cache_failure(self, search):
        for status in ["verified", "cache_error"]:
            item = Item(verification_status=status, verified=status == "verified", inliers=12)
            base = Item(query_status="ok", candidates=[item])
            cfg = {"verification": {"enabled": True, "retry_weak": True}}
            self.assertEqual(retry_weak(None, None, None, cfg, base, None)[2], "skipped")
        search.assert_not_called()

    @patch("image_retrieval.robust.verify_and_rerank")
    @patch("image_retrieval.robust._search_with_features")
    def test_fallback_keeps_features_paired(self, search, rank):
        base = Item(query_status="no_features", candidates=[])
        cfg = {"verification": {"enabled": True, "retry_weak": True}}
        search.return_value = (Item(candidates=[1]), "enhanced")
        for n in (11, 12):
            ranked = Item(candidates=[Item(verified=True, inliers=n)])
            rank.return_value = ranked
            got = retry_weak(None, None, None, cfg, base, "original")
            expected = (ranked, "enhanced", "adopted") if n == 12 else (base, "original", "retained")
            self.assertEqual(got, expected)
