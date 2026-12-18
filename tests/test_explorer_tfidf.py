"""The text feature pipeline offers local sparse TF-IDF alongside the model."""
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.decomposition import PCA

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

    def test_centered_pca_matches_dense_reference_without_densifying_terms(self):
        dense = np.array([[1., 0., 3.], [2., 3., 0.], [1., 1., 1.], [0., 2., 2.]])
        with patch.object(csr_matrix, "toarray", side_effect=AssertionError("Full matrix was densified")):
            reduced = main.sparse_pca_scores(csr_matrix(dense), 2)
        expected = PCA(n_components=2).fit_transform(dense)
        np.testing.assert_allclose(reduced.mean(axis=0), 0, atol=1e-6)
        np.testing.assert_allclose(reduced @ reduced.T, expected @ expected.T, atol=1e-6)
        self.assertEqual(reduced.dtype, np.float32)
        full = main.sparse_pca_scores(csr_matrix(dense), 50)
        self.assertEqual(full.shape, (4, 3))
        np.testing.assert_allclose(full @ full.T, (dense - dense.mean(0)) @ (dense - dense.mean(0)).T, atol=1e-6)
        self.assertEqual(main.sparse_pca_scores(csr_matrix(dense[:2]), 50).shape, (2, 1))
        np.testing.assert_array_equal(main.sparse_pca_scores(csr_matrix(np.ones((4, 3))), 2), 0.)

    def test_pca_applies_after_tfidf_and_raw_is_still_available(self):
        items = [{"text": text} for text in ("red river", "red forest", "blue river")]
        dataset = {"modality": "text"}
        reduced = main._vectorize_dataset(dataset, items, {"method": "tfidf", "pca_dimensions": 50}, lambda _: None)
        raw = main._vectorize_dataset(dataset, items, {"method": "tfidf", "pca_dimensions": 0}, lambda _: None)
        self.assertEqual(reduced.shape, (3, 2))
        self.assertFalse(issparse(reduced))
        self.assertTrue(issparse(raw))

    def test_pca_can_return_more_than_512_text_dimensions(self):
        dataset = {"modality": "text"}
        settings = main._validated_vectorizer(
            dataset, {"method": "tfidf", "pca_dimensions": 1024}
        )
        items = [{"text": f"token{i % 513}"} for i in range(514)]
        features = main._vectorize_dataset(dataset, items, settings, lambda _: None)
        self.assertEqual(features.shape, (514, 513))

    def test_invalid_settings_and_empty_vocabulary(self):
        dataset = {"modality": "text"}
        for settings in (
            {"method": "bad"},
            {"method": "tfidf", "ngram_max": 3},
            {"method": "tfidf", "max_features": True},
            {"method": "tfidf", "device": "mps"},
            {"method": "tfidf", "pca_dimensions": -1},
            {"method": "tfidf", "pca_dimensions": 1.5},
            {"method": "embeddinggemma", "pca_dimensions": 50},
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
