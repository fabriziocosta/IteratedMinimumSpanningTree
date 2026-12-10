"""Graph datasets can be imported on their own without a layout."""
import json
import unittest

from fastapi import HTTPException
from webapp.backend.app.ingest import parse_upload


class GraphIngestTests(unittest.TestCase):
    @staticmethod
    def parse(graphs):
        return parse_upload("graph", "graphs.json", json.dumps(graphs).encode())

    def test_wrapped_entries_preserve_ids_and_labels_without_coordinates(self):
        graph = {"directed": True, "nodes": ["a", "b"], "edges": [{"source": "a", "target": "b"}]}
        records = self.parse({"graphs": [
            {"id": "train-0", "split": "train", "is_attack": False, "dot": "digraph {}", "graph": graph},
            {"id": "test-0", "split": "test", "metadata": {"label": "review", "split": "holdout"}, "graph": graph}
        ]})
        self.assertEqual(records, [
            {"id": "train-0", "metadata": {"split": "train", "is_attack": False}, "graph": graph},
            {"id": "test-0", "metadata": {"split": "holdout", "label": "review"}, "graph": graph},
        ])

    def test_flat_entries_keep_existing_behavior(self):
        record = {"id": "a", "nodes": ["1"], "edges": [], "metadata": {"label": "demo"}}
        self.assertEqual(self.parse([record]), [{"id": "a", "graph": record, "metadata": record["metadata"]}])

    def test_bad_nested_graph_and_wrong_upload_control_have_clear_errors(self):
        for data, error in [
            ({"graphs": [{"graph": {"nodes": []}}]}, "nodes and edges arrays"),
            ({"graphs": [{"graph": {"nodes": ["a"], "edges": [{"source": "a", "target": "b"}]}}]}, "unknown node"),
            ({"points": [{"id": "x", "x": 0, "y": 0}]}, "Use Import layout"),
        ]:
            with self.subTest(error=error), self.assertRaises(HTTPException) as exc:
                self.parse(data)
            self.assertIn(error, exc.exception.detail)
