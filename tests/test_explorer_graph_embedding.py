"""Explicit NSPPK selection uses the same cache key as older graph runs."""
import unittest

from fastapi import HTTPException

from webapp.backend.app.main import _validated_vectorizer


class GraphEmbeddingTests(unittest.TestCase):
    def test_nsppk_is_default_and_explicit_choice_keeps_legacy_cache_key(self):
        dataset = {"modality": "graph"}
        settings = {"radius": 2, "distance": 3, "nbits": 12, "parallel": False}
        selected = {"method": "nsppk", **settings}
        self.assertEqual(_validated_vectorizer(dataset, settings), settings)
        self.assertEqual(_validated_vectorizer(dataset, selected), settings)
        self.assertEqual(selected["method"], "nsppk")

    def test_connector_simplex_and_parallel_options(self):
        dataset = {"modality": "graph"}
        settings = {"method": "nsppk", "radius": 2, "distance": 3, "connector": 1,
                    "use_simplex_features": True, "simplex_feature_order": 3, "parallel": True}
        options = _validated_vectorizer(dataset, settings)
        self.assertEqual(options, {k: v for k, v in settings.items() if k != "method"})
        self.assertEqual(_validated_vectorizer(dataset, {"use_simplex_features": True})["simplex_feature_order"], 2)
        self.assertEqual(_validated_vectorizer(dataset, {
            "connector": 0, "use_simplex_features": False, "simplex_feature_order": 3, "parallel": False,
        }), {"parallel": False})
        for inval in ({"connector": -1}, {"simplex_feature_order": 2.5}, {"parallel": "false"}, {"use_simplex_features": 1}):
            with self.subTest(inval=inval), self.assertRaises(HTTPException) as err:
                _validated_vectorizer(dataset, inval)
            self.assertEqual(err.exception.status_code, 400)

    def test_other_models_are_not_silently_used_for_graphs(self):
        with self.assertRaises(HTTPException) as err:
            _validated_vectorizer({"modality": "graph"}, {"method": "tfidf"})
        self.assertEqual(err.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
