import unittest
from types import SimpleNamespace
from unittest.mock import patch

from image_retrieval.contracts import Candidate, SearchResult
from image_retrieval.verification import _deep_prefix, verify_and_rerank


class DeepSearchTests(unittest.TestCase):
    def run_prefix(self, evidence, size=500):
        seen = []

        def check(batch):
            seen.extend(batch)
            return [(Candidate(str(i), str(i), 0, i, verified=i in evidence,
                               inliers=evidence.get(i, (0, 0))[0]),
                     evidence.get(i, (0, 0))[1]) for i in batch]

        ranked = _deep_prefix(list(range(1, size + 1)), check, 5)
        self.assertEqual(seen, list(range(1, len(ranked) + 1)))
        return ranked

    def test_bounds(self):
        for n in (0, 3, 21, 120, 500):
            self.assertEqual(len(self.run_prefix({}, n)), min(n, 400))

    def test_weak_evidence_and_repeated_destinations(self):
        evidence = {i: (15, 9) for i in range(1, 6)}
        evidence[136] = (40, 2)
        evidence[1] = (15, 2)
        evidence[160] = (33, 25)
        ranked = self.run_prefix(evidence)
        self.assertEqual(len(ranked), 200)
        self.assertEqual([c.initial_rank for c in ranked[:5]], [160, 2, 3, 4, 5])

    def test_first_batch(self):
        self.assertEqual(len(self.run_prefix({i: (16, 8) for i in range(1, 6)})), 20)

    def test_optional_and_disabled(self):
        items = [Candidate(str(i), str(i), 0, i) for i in range(1, 41)]
        initial = SearchResult(items)
        index = SimpleNamespace(metadata={'feature_cache': {c.image_id: c.image_id for c in items}})
        points = [SimpleNamespace(trainIdx=i) for i in range(16)]
        def load(path):
            return SimpleNamespace(image_id=path.name, relative_path=path.name)
        with patch('image_retrieval.features.load_features', side_effect=load), patch(
                'image_retrieval.verification._match', return_value=('verified', points, points)):
            for enabled, deep, n in [(True, True, 20), (False, True, 40), (True, False, 40)]:
                cfg = {'verification': {'enabled': enabled, 'deep_search': deep},
                       'retrieval': {'display_top_k': 5}}
                result = verify_and_rerank(SimpleNamespace(status='ok'), initial, index, cfg)
                self.assertEqual(len(result.candidates), n)
                self.assertEqual([c.final_rank for c in result.candidates], list(range(1, n+1)))
        self.assertTrue(all(c.final_rank is None for c in items))


    def test_ui_opt_in(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest
        from image_retrieval import app
        root = Path(__file__).resolve().parents[1]
        with patch.object(app, "_show_results") as show:
            ui = AppTest.from_file(str(root / "scripts/formal_app.py")).run()
            self.assertFalse(ui.checkbox(key="deep_search").value)
            ui.checkbox(key="deep_search").check().run()
            self.assertFalse(ui.exception)
            self.assertEqual(show.call_args.args[2]["retrieval"]["candidate_count"], 400)
            ui.toggle(key="verify").set_value(False).run()
            self.assertFalse(ui.exception)
            self.assertFalse(show.call_args.args[2]["verification"]["deep_search"])
            self.assertEqual(show.call_args.args[2]["retrieval"]["candidate_count"], 25)
