"""Read-only intake previews and the single cross-dataset saved-map catalog."""
from io import BytesIO
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from webapp.backend.app import main
from webapp.backend.app.ingest import parse_upload
from webapp.backend.app.intake_preview import inspect_upload
from webapp.backend.app.store import Store


def test_csv_detection_and_column_roles():
    raw = b"id,x,y,group\n1,.2,3,0\n2,.3,4,1\n"
    result = inspect_upload("data.csv", BytesIO(raw))
    assert result["modality"] == "tabular" and result["count"] == 2
    assert result["id_column"] == "id"
    assert len(result["samples"]) == 2
    items = parse_upload("tabular", "data.csv", raw, label_column="group")
    assert items[0]["vector"] == [.2, 3.]
    assert items[0]["metadata"]["group"] == "0"
    text = inspect_upload("docs.csv", BytesIO(b"id,body,label\n1,hello,a\n2,world,b\n"))
    assert text["modality"] == "text" and text["text_column"] == "body"
    assert text["label_column"] == "label"
    ambiguous = inspect_upload("docs.csv", BytesIO(b"heading,story\none,hello\ntwo,world\n"))
    assert ambiguous["modality"] == "text" and "text" in ambiguous["ambiguous"]


def test_image_and_graph_and_layout_preview():
    raw = BytesIO()
    img = BytesIO()
    Image.new("RGB", (18, 18), "red").save(img, format="PNG")
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("a/one.png", img.getvalue())
        archive.writestr("a/two.png", img.getvalue())
        archive.writestr("__MACOSX/.extra.png", b"not an image")
    preview = inspect_upload("pixels.zip", raw)
    assert preview["modality"] == "image" and preview["count"] == 2
    assert len(preview["thumbnails"]) == 2 and preview["thumbnails"][0].startswith("data:image/png;base64,")
    graph = inspect_upload("g.json", BytesIO(b'{"graphs":[{"id":"g1","nodes":[1,2],"edges":[]}]}'))
    assert graph["modality"] == "graph" and graph["count"] == 1
    assert graph["samples"][0]["Nodes"] == "2"
    nested = inspect_upload("nested.json", BytesIO(b'{"graphs":[{"id":"g1","graph":{"nodes":[1,2],"edges":[]}}]}'))
    assert nested["modality"] == "graph"
    layout = inspect_upload("map.json", BytesIO(b'{"format":"imste-layout-v1","points":[{"id":"a"}]}'))
    assert layout["modality"] == "layout" and layout["count"] == 1


def test_catalog_cross_dataset_excludes_hidden_incomplete_and_viewport_refits(tmp_path):
    s = Store(tmp_path)
    one = s.create_dataset("One", "tabular", [{"id": str(i), "vector": [i]} for i in range(4)])
    two = s.create_dataset("Two", "text", [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}])
    hidden = s.create_dataset("Hidden", "text", [{"id": "a", "text": "A"}])
    for dataset, name, settings, n in [(one, "Full", {"vectorizer": {"pca_dimensions": 50, "normalization": "standard"}, "estimator": {"metric": "cosine", "n_msts": 3, "n_epochs": 1200, "local_refinement": True}, "local_refinement_result": {"applied": True}}, 4), (one, "Local", {"viewport_refit": {"count": 2}}, 2),
                                        (two, "Other", {}, 2), (hidden, "Private", {}, 1)]:
        r = s.create_run(dataset["id"], settings, name)
        path = s.run_dir(r["id"]) / "coordinates.npy"
        np.save(path, np.zeros((n, 2)))
        s.update_run(r["id"], status="succeeded", coordinate_path=str(path))
    s.create_run(two["id"], {}, "Not ready")
    s.set_dataset_picker_hidden([hidden["id"]], True)
    with patch.object(main, "store", s):
        entries = main.saved_map_catalog()
    assert {e["name"]: e["count"] for e in entries} == {"Full": 4, "Other": 2}
    assert any(entry["name"] == "Local" for entry in s.runs(one["id"]))
    assert {e["dataset_name"] for e in entries} == {"One", "Two"}

    full = next(e for e in entries if e["name"] == "Full")
    assert full["input_details"] == "Numeric features · standardized · PCA 50D"
    assert full["fit_details"] == "IMSTE + local refinement · cosine · 3 MSTs · 1200 epochs"


def test_saved_map_details_distinguish_imports_tuned_and_skipped_refinements():
    assert main._saved_map_details({"settings": {"imported_layout": True}}, "graph")["fit_details"] == "Imported 2D layout"
    details = main._saved_map_details({"settings": {"vectorizer": {"method": "tfidf", "pca_dimensions": 100},
        "estimator": {"metric": "euclidean", "n_msts": 4}, "tuning_results": {"best_params": {"n_msts": 4}},
        "local_refinement_result": {"applied": False}}}, "text")
    assert details["input_details"] == "TF-IDF · PCA 100D"
    assert details["fit_details"] == "IMSTE · refinement skipped · tuned · euclidean · 4 MSTs"
