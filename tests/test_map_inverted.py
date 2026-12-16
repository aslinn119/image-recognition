import unittest
from types import SimpleNamespace

import numpy as np

from image_retrieval.metrics import average_precision, reranked_ids
from image_retrieval.retrieval import rank_scores, score_gallery
from image_retrieval.contracts import RetrievalModel


class RankingTests(unittest.TestCase):
    def test_ap_includes_tail_and_missing_positives(self):
        ids = list(range(25))
        self.assertAlmostEqual(average_precision(ids, {0, 24, 30}), (1 + 2/25)/3)
        self.assertEqual(average_precision([], {0}), 0)
        self.assertIsNone(average_precision(ids, set()))
        with self.assertRaises(ValueError):
            average_precision([1, 1], {1})

    def test_reranking_keeps_unchecked_tail(self):
        self.assertEqual(reranked_ids([1, 2, 3, 4], [2, 1]), [2, 1, 3, 4])
        with self.assertRaises(ValueError):
            reranked_ids([1, 2, 3], [1, 3])

    def test_inverted_has_same_scores_and_stable_tie_order(self):
        matrix = np.array([[0., 1., 0.], [0., 1., 0.], [0., 0., 0.]])
        model = RetrievalModel(np.ones(3), matrix, {})
        entries = [SimpleNamespace(image_id=x) for x in 'bac']
        for vector in np.eye(3):
            expected = score_gallery(model, vector)
            scores = score_gallery(model, vector, 'inverted')
            np.testing.assert_allclose(scores, expected)
            self.assertEqual(rank_scores(scores, entries), [1, 0, 2])
        with self.assertRaises(ValueError):
            score_gallery(model, vector, 'unknown')

    def test_sparse_random_matrix(self):
        rng = np.random.default_rng(421)
        mat = rng.uniform(size=(100, 64))
        mat[mat < .85] = 0.
        mat /= np.maximum(1, np.linalg.norm(mat, axis=1, keepdims=True))
        model = RetrievalModel(np.ones(64), mat, {})
        for q in mat[:10]:
            np.testing.assert_allclose(score_gallery(model, q), score_gallery(model, q, "inverted"))
