from __future__ import annotations

import click
import numpy as np
import pytest
from shapely.geometry import Point
from shapely.geometry import box

from wsinsight.cli._geojson import normalized_geojson_class_names
from wsinsight.geojson import geojson_file_sha256
from wsinsight.geojson import labeled_patches_for_annotations
from wsinsight.geojson import normalized_geojson_class_name
from wsinsight.geojson import normalized_geojson_review_status
from wsinsight.geojson import qupath_geojson_patch_coordinates
from wsinsight.geojson import validate_geojson_image_association
from wsinsight.uri_path import URIPath


def test_geojson_class_names_are_normalized_deduplicated_and_ordered():
    assert normalized_geojson_class_names(
        [" Tumor ", "stroma", "TUMOR"], property_name="classification"
    ) == ["stroma", "tumor"]


@pytest.mark.parametrize("value", [None, "", "  ", 3])
def test_geojson_class_names_reject_missing_or_invalid_labels(value):
    with pytest.raises(click.ClickException, match="non-empty"):
        normalized_geojson_class_names([value], property_name="classification")


def test_geojson_classification_objects_from_wsinsight_export_are_supported():
    assert (
        normalized_geojson_class_name(
            {"name": " Tumor ", "color": [255, 0, 0]},
            feature_index=0,
            property_name="classification",
        )
        == "tumor"
    )
    assert (
        normalized_geojson_class_name(
            '{ "name": " Tumor ", "color": [255, 0, 0] }',
            feature_index=0,
            property_name="classification",
        )
        == "tumor"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("human_reviewed", "human_reviewed"),
        ("Model Generated", "model_generated"),
        (None, "unreviewed"),
    ],
)
def test_geojson_review_status_is_normalized(value, expected):
    assert normalized_geojson_review_status(value, feature_index=0) == expected


def test_geojson_review_status_rejects_unrecognized_claims():
    with pytest.raises(ValueError, match="review_status must be"):
        normalized_geojson_review_status("reviewed", feature_index=0)


def test_geojson_image_association_is_checked_when_present(tmp_path):
    slide = tmp_path / "slide.svs"
    assert (
        validate_geojson_image_association(
            [{"image_name": "slide.svs"}, {"image_uri": str(slide)}],
            image_uri=str(slide),
        )
        == 2
    )
    assert (
        validate_geojson_image_association(
            [{"classification": "tumor"}], image_uri=str(slide)
        )
        == 0
    )
    with pytest.raises(ValueError, match="does not match the paired slide"):
        validate_geojson_image_association(
            [{"image_uri": str(tmp_path / "other.svs")}],
            image_uri=str(slide),
        )
    with pytest.raises(ValueError, match="does not match the paired slide"):
        validate_geojson_image_association(
            [{"image_name": "other.svs"}], image_uri=str(slide)
        )


def test_qupath_geojson_coordinates_are_full_resolution_pixels():
    assert qupath_geojson_patch_coordinates(
        [Point(100, 50)], 20, slide_width=200, slide_height=100
    ).tolist() == [[90, 40]]


def test_qupath_geojson_coordinates_reject_invalid_geometry():
    with pytest.raises(ValueError, match="invalid geometry"):
        qupath_geojson_patch_coordinates([None], 20, slide_width=200, slide_height=100)


def test_qupath_geojson_coordinates_reject_geometry_outside_the_slide():
    with pytest.raises(ValueError, match="outside the slide bounds"):
        qupath_geojson_patch_coordinates(
            [Point(201, 50)], 20, slide_width=200, slide_height=100
        )


def test_annotation_geojson_labels_only_patches_with_unambiguous_centers():
    coords = np.array([[0, 0, 10, 10], [20, 0, 10, 10], [50, 0, 10, 10]])
    result_coords, probabilities = labeled_patches_for_annotations(
        [box(0, 0, 20, 20), box(20, 0, 40, 20)],
        [" Tumor ", "stroma"],
        coords,
        ["stroma", "tumor"],
        property_name="classification",
        slide_width=100,
        slide_height=100,
    )
    assert result_coords.tolist() == [[0, 0, 10, 10], [20, 0, 10, 10]]
    assert probabilities.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_annotation_geojson_rejects_conflicting_labels_at_a_patch_center():
    with pytest.raises(ValueError, match="conflicting GeoJSON classes"):
        labeled_patches_for_annotations(
            [box(0, 0, 20, 20), box(0, 0, 20, 20)],
            ["tumor", "stroma"],
            np.array([[0, 0, 10, 10]]),
            ["stroma", "tumor"],
            property_name="classification",
            slide_width=100,
            slide_height=100,
        )


def test_geojson_source_sha256_tracks_exact_file_bytes(tmp_path):
    source = tmp_path / "slide.geojson"
    source.write_bytes(b'{"type":"FeatureCollection","features":[]}')
    assert geojson_file_sha256(URIPath(source)) == (
        "ed778c73ea51338d6576fb5992b189f2b94d9f3d5e199f46c1af520d6b0b3e6c"
    )
