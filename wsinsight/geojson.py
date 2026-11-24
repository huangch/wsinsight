from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import unquote
from urllib.parse import urlsplit

import numpy as np
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from .uri_path import URIPath


def normalized_geojson_class_name(
    value: object, *, feature_index: int, property_name: str
) -> str:
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            serialized = json.loads(value)
        except json.JSONDecodeError:
            serialized = None
        if isinstance(serialized, Mapping):
            value = serialized.get("name")
    if isinstance(value, Mapping):
        value = value.get("name")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"GeoJSON feature {feature_index} must have a non-empty "
            f"{property_name!r} class label"
        )
    return value.strip().replace(" ", "_").lower()


def normalized_geojson_review_status(value: object, *, feature_index: int) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unreviewed"
    if not isinstance(value, str):
        raise ValueError(
            f"GeoJSON feature {feature_index} has an invalid review_status"
        )
    status = value.strip().lower().replace("-", "_").replace(" ", "_")
    if status not in {"human_reviewed", "model_generated", "unreviewed"}:
        raise ValueError(
            f"GeoJSON feature {feature_index} review_status must be "
            "'human_reviewed', 'model_generated', or 'unreviewed'"
        )
    return status


def _same_image_uri(candidate: str, expected: str) -> bool:
    candidate_parts, expected_parts = urlsplit(candidate), urlsplit(expected)
    if candidate_parts.scheme in ("", "file") and expected_parts.scheme in ("", "file"):
        candidate_path = (
            unquote(candidate_parts.path) if candidate_parts.scheme else candidate
        )
        expected_path = (
            unquote(expected_parts.path) if expected_parts.scheme else expected
        )
        return (
            Path(candidate_path).expanduser().resolve()
            == Path(expected_path).expanduser().resolve()
        )
    return candidate.rstrip("/") == expected.rstrip("/")


def _image_basename(uri: str) -> str:
    parts = urlsplit(uri)
    path = unquote(parts.path) if parts.scheme else uri
    return PurePosixPath(path.replace("\\", "/")).name


def validate_geojson_image_association(
    feature_properties: Iterable[Mapping[str, object]], *, image_uri: str
) -> int:
    """Validate optional per-feature image_uri/image_name declarations and count them."""
    declarations = 0
    for index, properties in enumerate(feature_properties):
        for field in ("image_uri", "image_name"):
            value = properties.get(field)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            declarations += 1
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"GeoJSON feature {index} has an invalid {field} image association"
                )
            matches = (
                _same_image_uri(value.strip(), image_uri)
                if field == "image_uri"
                else PurePosixPath(value.strip().replace("\\", "/")).name
                == _image_basename(image_uri)
            )
            if not matches:
                raise ValueError(
                    f"GeoJSON feature {index} {field} does not match the paired slide"
                )
    return declarations


def geojson_file_sha256(path: URIPath) -> str:
    digest = hashlib.sha256()
    with open(path.materialize(), "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_geometry(
    geometry: object, index: int, slide_width: float, slide_height: float
) -> BaseGeometry:
    if (
        not isinstance(geometry, BaseGeometry)
        or geometry.is_empty
        or not geometry.is_valid
    ):
        raise ValueError(f"GeoJSON feature {index} has empty or invalid geometry")

    min_x, min_y, max_x, max_y = geometry.bounds
    if not all(math.isfinite(value) for value in (min_x, min_y, max_x, max_y)):
        raise ValueError(f"GeoJSON feature {index} has non-finite coordinates")
    if min_x < 0 or min_y < 0 or max_x > slide_width or max_y > slide_height:
        raise ValueError(
            f"GeoJSON feature {index} is outside the slide bounds "
            f"({slide_width} x {slide_height}); confirm the file matches the slide "
            "and uses full-resolution pixel coordinates"
        )
    return geometry


def qupath_geojson_patch_coordinates(
    geometries: Iterable[Optional[BaseGeometry]],
    patch_size_px: int,
    *,
    slide_width: float,
    slide_height: float,
) -> np.ndarray:
    """Convert QuPath full-resolution pixel geometries to top-left patch coordinates."""
    if patch_size_px <= 0 or slide_width <= 0 or slide_height <= 0:
        raise ValueError("patch size and slide dimensions must be positive")

    half_patch_size = round(patch_size_px / 2)
    coordinates = []
    for index, geometry in enumerate(geometries):
        centroid = _validate_geometry(
            geometry, index, slide_width, slide_height
        ).centroid
        x, y = float(centroid.x), float(centroid.y)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"GeoJSON feature {index} has non-finite coordinates")
        coordinates.append(
            [int(np.rint(x - half_patch_size)), int(np.rint(y - half_patch_size))]
        )

    return np.asarray(coordinates, dtype=np.int32).reshape((-1, 2))


def labeled_patches_for_annotations(
    geometries: Sequence[Optional[BaseGeometry]],
    labels: Sequence[object],
    patch_coords: np.ndarray,
    class_names: Sequence[str],
    *,
    property_name: str,
    slide_width: float,
    slide_height: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep patches whose centers lie in exactly one class of QuPath annotation."""
    if len(geometries) != len(labels):
        raise ValueError("GeoJSON geometries and class labels must have equal lengths")
    if not geometries:
        raise ValueError("GeoJSON annotation file has no features")
    if not class_names:
        raise ValueError("GeoJSON annotation classes are empty")

    class_indices = {name: index for index, name in enumerate(class_names)}
    checked_geometries = []
    feature_class_indices = []
    for index, (geometry, label) in enumerate(zip(geometries, labels, strict=True)):
        if not isinstance(geometry, (BaseGeometry, type(None))):
            raise ValueError(f"GeoJSON feature {index} has invalid geometry")
        geometry = _validate_geometry(geometry, index, slide_width, slide_height)
        if geometry.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(
                f"GeoJSON feature {index} must be a Polygon or MultiPolygon annotation"
            )
        class_name = normalized_geojson_class_name(
            label, feature_index=index, property_name=property_name
        )
        if class_name not in class_indices:
            raise ValueError(
                f"GeoJSON feature {index} class {class_name!r} is not in the model class mapping"
            )
        checked_geometries.append(geometry)
        feature_class_indices.append(class_indices[class_name])

    patch_coords = np.asarray(patch_coords)
    if patch_coords.ndim != 2 or patch_coords.shape[1] != 4:
        raise ValueError("patch_coords must have shape (N, 4)")

    patch_centers = [
        Point(x + width / 2, y + height / 2) for x, y, width, height in patch_coords
    ]
    matches = STRtree(checked_geometries).query(patch_centers, predicate="intersects")
    patch_classes: dict[int, int] = {}
    for patch_index, feature_index in matches.T:
        patch_index, feature_index = int(patch_index), int(feature_index)
        class_index = feature_class_indices[feature_index]
        previous = patch_classes.setdefault(patch_index, class_index)
        if previous != class_index:
            raise ValueError(
                f"patch {patch_index} center is covered by conflicting GeoJSON classes"
            )

    if not patch_classes:
        raise ValueError("no patch centers fall within labeled GeoJSON annotations")

    selected = np.array(sorted(patch_classes), dtype=np.int64)
    probs = np.zeros((len(selected), len(class_names)), dtype=np.float32)
    for row, patch_index in enumerate(selected):
        probs[row, patch_classes[int(patch_index)]] = 1.0
    return patch_coords[selected], probs
