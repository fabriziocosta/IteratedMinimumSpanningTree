"""Regression tests for inexpensive previews and on-demand full graph SVGs."""

import asyncio
from io import BytesIO
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree


class ExplorerGraphvizTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from webapp.backend.app.store import Store

        cls.workspace = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.workspace.cleanup)
        with patch.dict(os.environ, {"IMSTE_WEBAPP_WORKSPACE": cls.workspace.name}):
            from webapp.backend.app import main
        cls.app = main
        cls.store = Store(cls.workspace.name)
        patcher = patch.object(main, "store", cls.store)
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def setUp(self):
        self.app._cached_graph_preview.cache_clear()
        self.app._cached_graph_detail.cache_clear()
        self.app._cached_graphviz_svg.cache_clear()
        items = self.app.parse_upload("graph", "sample.json", json.dumps({"graphs": [
            {"id": "example", "directed": True, "nodes": [
                {"id": "a", "label": 'Café "one"'},
                {"id": "b", "label": "Second node"},
            ], "edges": [{"source": "a", "target": "b", "label": "link"}]},
            {"id": "has-dot", "nodes": [{"id": "plain", "label": "Structured graph"}, {"id": "unlabeled"}],
             "edges": [], "dot": "Not executable DOT"},
        ]}).encode())
        self.dataset_id = self.store.create_dataset("Fixture", "graph", items)["id"]

    def test_selection_and_neighbor_preview_do_not_render(self):
        with patch.object(self.app.subprocess, "run") as render, patch.object(
                self.app.nx, "kamada_kawai_layout") as layout:
            selected = self.app.get_item(self.dataset_id, "example", "preview")
            self.assertEqual([n["label"] for n in selected["graph_view"]["nodes"]],
                             ['Café "one"', "Second node"])
            self.assertIn("graphviz.svg", selected["graph_svg_url"])
            self.assertEqual(selected["metadata"]["edge_count"], 1)
            self.assertEqual(len(self.app.get_item(self.dataset_id, "has-dot", "preview")["graph_view"]["nodes"]), 2)
            neighbors = self.app.source_previews(self.dataset_id, {"item_ids": ["has-dot"]})
            self.assertEqual(len(neighbors[0]["graph_view"]["nodes"]), 2)
            self.assertEqual(neighbors[0]["graph_view"]["nodes"][0]["label"], "Structured graph")
            self.assertNotIn("label", neighbors[0]["graph_view"]["nodes"][1])
            self.assertNotIn("graph_svg_url", neighbors[0])
            render.assert_not_called()
            layout.assert_not_called()

    def test_force_layout_returns_topology_without_server_layout(self):
        with patch.object(self.app, "_cached_graph_detail") as layout, patch.object(
                self.app.subprocess, "run") as render:
            item = self.app.get_item(self.dataset_id, "example", "force")
        graph = item["force_graph"]
        self.assertTrue(graph["directed"])
        self.assertEqual(graph["nodes"][0]["label"], 'Café "one"')
        self.assertEqual(graph["edges"], [{"source": "a", "target": "b", "label": "link"}])
        self.assertNotIn("x", graph["nodes"][0])
        self.assertNotIn("graph_svg_url", item)
        self.assertIn("force", self.app.graph_layouts()["available"])
        self.assertNotIn("kamada_kawai", self.app.graph_layouts()["available"])
        layout.assert_not_called()
        render.assert_not_called()

    def test_import_saved_layout_does_not_recalculate_coordinates(self):
        import numpy as np
        from fastapi import UploadFile

        points = [{"id": "point-1", "x": -2.1, "y": 3.7,
                   "graph": {"nodes": [{"id": "n1"}], "edges": []}}]
        payload = json.dumps({"format": "imste-layout-v1", "points": points}).encode()
        imported = asyncio.run(self.app.import_layout(UploadFile(BytesIO(payload), filename="layout.json")))
        self.assertEqual(imported["run"]["status"], "succeeded")
        self.assertEqual(imported["run"]["stage"], "imported")
        np.testing.assert_array_equal(np.load(imported["run"]["coordinate_path"]), [[-2.1, 3.7]])

    @unittest.skipUnless(shutil.which("dot"), "Graphviz is not installed")
    def test_native_svg_without_saved_dot_is_cached(self):
        with patch.object(self.app.subprocess, "run", wraps=subprocess.run) as render:
            first = self.app.graphviz_svg(self.dataset_id, "example")
            second = self.app.graphviz_svg(self.dataset_id, "example")
            self.assertEqual(first.body, second.body)
            self.assertIn("private", first.headers["cache-control"])
            self.assertIn("sandbox", first.headers["content-security-policy"])
            self.assertEqual(render.call_count, 1)
        root = ElementTree.fromstring(first.body)
        captions = [node.text for node in root.iter("{http://www.w3.org/2000/svg}text")]
        self.assertIn('Café "one"', captions)
        self.assertIn("link", captions)
        self.assertIn(b"<polygon", first.body)  # Graphviz arrowhead.

    @unittest.skipUnless(shutil.which("dot"), "Graphviz is not installed")
    def test_notebook_style_uses_stored_types_and_provenance(self):
        graph = {
            "title": "Example with prior context",
            "directed": True,
            "nodes": [
                {"id": "a", "node_type": "event", "label": "Selected & <current>", "focal": True},
                {"id": "b", "node_type": "resource", "label": "Resource", "provenance": [{"source_field": "resource.name"}]},
            ],
            "edges": [{"source": "a", "target": "b",
                       "label": "PRECEDES_SHARED_ACTOR|PRECEDES_SHARED_RESOURCE",
                       "numeric_features": {"time_delta_seconds": 24}}],
        }
        dataset = self.store.create_dataset("Styled fixture", "graph", [{"id": "styled", "graph": graph, "metadata": {}}])
        svg = self.app.graphviz_svg(dataset["id"], "styled").body
        root = ElementTree.fromstring(svg)
        captions = [node.text for node in root.iter("{http://www.w3.org/2000/svg}text")]
        self.assertIn("Example with prior context", captions)
        self.assertIn("Selected & <current>", captions)
        self.assertIn("prov: resource.name", captions)
        self.assertIn("[time_delta_s=24]", captions)
        self.assertIn("PRECEDES_SHARED_ACTOR", captions)
        self.assertIn("PRECEDES_SHARED_RESOURCE", captions)
        for expected in (b"#ffedd5", b"#dcfce7", b"#7c3aed", b"stroke-dasharray"):
            self.assertIn(expected, svg)

    @unittest.skipUnless(shutil.which("dot"), "Graphviz is not installed")
    def test_saved_graph_is_rendered_without_executing_uploaded_dot(self):
        result = self.app.graphviz_svg(self.dataset_id, "has-dot")
        self.assertIn(b"Structured graph", result.body)


if __name__ == "__main__":
    unittest.main()
