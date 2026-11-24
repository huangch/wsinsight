from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import fsspec
import h5py
import numpy as np
import pandas as pd
import pytest

from wsinsight.cli._meta import write_runtime_metadata
from wsinsight.modellib import run_inference as inference
from wsinsight.uri_path import URIPath
from wsinsight.write_geojson import _dataframe_to_geojson_box_fast


def test_wsinsight_export_geojson_runs_through_inference_and_metadata(
    tmp_path, monkeypatch
):
    results_dir = tmp_path / "results"
    patch_dir = results_dir / "patches"
    patch_dir.mkdir(parents=True)
    remote_namespace = hashlib.sha256(str(tmp_path).encode()).hexdigest()[:12]
    annotation_dir = URIPath(f"memory:///{remote_namespace}/geojson-contract-fixture")
    slide_path = tmp_path / "slide.svs"
    patch_path = patch_dir / "slide.h5"

    with h5py.File(patch_path, "w") as patch_file:
        slide = patch_file.create_group("slide")
        slide.attrs["slide_path"] = str(slide_path)
        slide.attrs["slide_mpp"] = 0.5
        slide.attrs["slide_width"] = 100
        slide.attrs["slide_height"] = 100
        coords = patch_file.create_dataset("coords", data=np.array([[0, 0]]))
        coords.attrs["patch_level"] = 0
        coords.attrs["patch_size"] = 10
        patch_file.create_dataset(
            "images", data=np.zeros((1, 10, 10, 3), dtype=np.uint8)
        )

    collection = _dataframe_to_geojson_box_fast(
        pd.DataFrame(
            {
                "minx": [0],
                "miny": [0],
                "width": [20],
                "height": [20],
                "prob_tumor": [1.0],
                "producer_score": [0.93],
            }
        ),
        prob_cols=["prob_tumor"],
        overlap=0.0,
        set_classification=True,
        class_names=["tumor"],
    )
    properties = collection["features"][0]["properties"]
    properties.update(
        {
            "image_uri": str(slide_path),
            "image_name": slide_path.name,
            "review_status": "model_generated",
            "third_party_id": "region-42",
        }
    )
    source_path = annotation_dir / "slide.geojson"
    source_bytes = json.dumps(collection).encode()
    with fsspec.open(str(source_path), "wb") as source_file:
        source_file.write(source_bytes)

    monkeypatch.setenv("WSINFER_FORCE_CPU", "1")
    monkeypatch.setattr(
        inference.torch.utils.data, "DataLoader", lambda *args, **kwargs: None
    )
    model_info = SimpleNamespace(
        config=SimpleNamespace(
            class_names=["tumor"], patch_size_pixels=10, spacing_um_px=0.5
        )
    )
    run_args = dict(
        wsi_dir=None,
        slide_paths=None,
        results_dir=URIPath(results_dir),
        region_inference_dir=None,
        qupath_measurement_detection_dir=None,
        qupath_geojson_detection_dir=None,
        qupath_geojson_annotation_dir=URIPath(annotation_dir),
        qupath_name_as_class=False,
        model_info=model_info,
        halo_size_px=0,
        batch_size=1,
        num_workers=0,
        overwrite=True,
    )
    wrong_collection = json.loads(source_bytes)
    wrong_collection["features"][0]["properties"]["image_uri"] = str(
        tmp_path / "wrong-slide.svs"
    )
    wrong_annotation_dir = URIPath(
        f"memory:///{remote_namespace}/wrong-annotation-fixture"
    )
    with fsspec.open(str(wrong_annotation_dir / "slide.geojson"), "wb") as source_file:
        source_file.write(json.dumps(wrong_collection).encode())
    wrong_run_args = {
        **run_args,
        "qupath_geojson_annotation_dir": wrong_annotation_dir,
    }
    with pytest.raises(ValueError, match="image_uri does not match the paired slide"):
        inference.run_inference(**wrong_run_args, geojson_provenance=[])

    provenance = []
    failed_patching, failed_inference = inference.run_inference(
        **run_args, geojson_provenance=provenance
    )

    assert failed_patching == [] and failed_inference == []
    assert provenance == [
        {
            "role": "annotation",
            "source_uri": str(source_path),
            "sha256": hashlib.sha256(source_bytes).hexdigest(),
            "image_uri": str(slide_path),
            "pairing": {
                "method": "slide_basename_geojson_filename",
                "validated_feature_image_declarations": 2,
            },
            "image_dimensions_px": [100, 100],
            "pixel_spacing_um_px": 0.5,
            "feature_count": 1,
            "class_property": "classification",
            "class_mapping": {"tumor": 0},
            "feature_classes": ["tumor"],
            "feature_review_statuses": ["model_generated"],
            "coordinate_system": "full-resolution pixels; origin top-left",
        }
    ]
    output = pd.read_csv(results_dir / "model-outputs-csv" / "slide.csv")
    assert output[["minx", "miny", "width", "height"]].values.tolist() == [
        [0, 0, 10, 10]
    ]
    assert output["prob_tumor"].tolist() == [1.0]
    with fsspec.open(str(source_path), "rb") as source_file:
        original = json.loads(source_file.read())["features"][0]["properties"]
    assert original["third_party_id"] == "region-42"
    assert original["measurements"]["producer_score"] == 0.93

    metadata_path = write_runtime_metadata(
        results_dir,
        "infer",
        params={},
        extra={"model": {}, "geojson_inputs": provenance},
    )
    metadata = json.loads(metadata_path.read_text())
    assert metadata["geojson_inputs"] == provenance
