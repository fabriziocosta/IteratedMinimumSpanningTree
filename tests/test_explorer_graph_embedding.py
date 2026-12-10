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

    def test_other_models_are_not_silently_used_for_graphs(self):
        with self.assertRaises(HTTPException) as err:
            _validated_vectorizer({"modality": "graph"}, {"method": "tfidf"})
        self.assertEqual(err.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
