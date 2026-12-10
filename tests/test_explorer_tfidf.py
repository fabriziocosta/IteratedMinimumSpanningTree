"""The text feature pipeline offers local sparse TF-IDF alongside the model."""
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np
from scipy.sparse import issparse

from webapp.backend.app import main


class TfidfTests(unittest.TestCase):
    def test_sparse_features_with_word_pairs_and_vocabulary_limit(self):
        dataset = {"modality": "text"}
        items = [{"text": "red river"}, {"text": "red forest"}, {"text": "blue river"}]
        updates = []
        with patch.object(main, "make_preprocessor", side_effect=AssertionError("No model needed")):
            words = main._vectorize_dataset(dataset, items, {"method": "tfidf", "ngram_max": 1}, updates.append)
            pairs = main._vectorize_dataset(dataset, items, {"method": "tfidf"}, updates.append)
            limited = main._vectorize_dataset(dataset, items, {"method": "tfidf", "max_features": 2}, updates.append)
        self.assertTrue(issparse(pairs))
        self.assertEqual(pairs.dtype, np.float32)
        self.assertGreater(pairs.shape[1], words.shape[1])
        self.assertEqual(limited.shape, (3, 2))
        self.assertEqual(updates[-1], 0.96)

    def test_invalid_settings_and_empty_vocabulary(self):
        dataset = {"modality": "text"}
        for settings in (
            {"method": "bad"},
            {"method": "tfidf", "ngram_max": 3},
            {"method": "tfidf", "max_features": True},
            {"method": "tfidf", "device": "mps"},
            {"ngram_max": 2},
        ):
            with self.subTest(settings=settings), self.assertRaises(HTTPException) as error:
                main._validated_vectorizer(dataset, settings)
            self.assertEqual(error.exception.status_code, 400)
        with self.assertRaisesRegex(ValueError, "no usable words"):
            main._vectorize_dataset(dataset, [{"text": "."}, {"text": "a"}], {"method": "tfidf"}, lambda _: None)
        self.assertEqual(main._validated_vectorizer(dataset, {"model_name": "legacy"}), {"model_name": "legacy"})


if __name__ == "__main__":
    unittest.main()
