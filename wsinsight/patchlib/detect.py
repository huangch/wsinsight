"""Native nucleus detectors that feed object-based crop classifiers."""

from __future__ import annotations

import logging
import math
from typing import Any

import cv2 as cv
import numpy as np
import numpy.typing as npt
import shapely
from scipy import ndimage
from shapely.geometry import Polygon
from shapely.geometry import box

logger = logging.getLogger(__name__)

# Cellpose holds several float maps per input pixel, so a whole slide cannot
# be evaluated at once. Blocks are read with a context margin so nuclei on a
# seam are segmented whole; each nucleus is kept by the block whose core holds
# its centroid, which partitions the slide and avoids duplicates.
DEFAULT_BLOCK_PX = 2048
DEFAULT_CONTEXT_PX = 64


def labels_to_objects(
    labels: npt.NDArray[np.integer],
    origin: tuple[int, int],
    core: tuple[int, int, int, int],
) -> tuple[list[tuple[float, float]], list[npt.NDArray[np.float32]]]:
    """Return slide-space centroids and closed contours of labels centred in core.

    ``core`` is ``(x0, y0, x1, y1)`` in the coordinates of ``labels``;
    ``origin`` is the slide position of ``labels[0, 0]``.
    """
    centroids: list[tuple[float, float]] = []
    contours: list[npt.NDArray[np.float32]] = []
    x0, y0, x1, y1 = core
    for index, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        sy, sx = slices
        cell = (labels[sy, sx] == index).astype(np.uint8)
        cy, cx = ndimage.center_of_mass(cell)
        cx += sx.start
        cy += sy.start
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        found, _ = cv.findContours(cell, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not found:
            continue
        ring = max(found, key=cv.contourArea).reshape(-1, 2).astype(np.float32)
        ring += (sx.start + origin[0], sy.start + origin[1])
        ring = np.vstack([ring, ring[:1]])
        centroids.append((cx + origin[0], cy + origin[1]))
        contours.append(ring)
    return centroids, contours


def _load_cellpose(model_name: str) -> Any:
    try:
        import torch

        from cellpose import models
    except ImportError as exc:
        raise RuntimeError(
            "object_detection 'cellpose' needs the cellpose package; "
            "install it with `pip install cellpose`."
        ) from exc
    return models.CellposeModel(
        gpu=torch.cuda.is_available(), pretrained_model=model_name
    )


def detect_cellpose(
    slide: Any,
    *,
    tissue: Polygon,
    mpp: float,
    options: dict[str, Any],
    model: Any = None,
) -> tuple[npt.NDArray[np.int32], list[npt.NDArray[np.float32]]]:
    """Segment nuclei inside ``tissue`` on the level-0 image with Cellpose.

    Returns ``(centroids, contours)`` in level-0 pixels, aligned row for row.
    """
    if model is None:
        model = _load_cellpose(options.get("model", "cpsam_v2"))
    diameter_um = options.get("diameter_um")
    eval_kwargs = {
        "diameter": diameter_um / mpp if diameter_um else None,
        "flow_threshold": options.get("flow_threshold", 0.4),
        "cellprob_threshold": options.get("cellprob_threshold", 0.0),
        "batch_size": options.get("batch_size", 8),
    }
    block = int(options.get("block_size_px", DEFAULT_BLOCK_PX))
    context = int(options.get("context_px", DEFAULT_CONTEXT_PX))
    width, height = slide.dimensions
    minx, miny, maxx, maxy = tissue.bounds

    centroids: list[tuple[float, float]] = []
    contours: list[npt.NDArray[np.float32]] = []
    for by in range(max(int(miny), 0), min(math.ceil(maxy), height), block):
        for bx in range(max(int(minx), 0), min(math.ceil(maxx), width), block):
            ex, ey = min(bx + block, width), min(by + block, height)
            if not tissue.intersects(box(bx, by, ex, ey)):
                continue
            x0, y0 = max(bx - context, 0), max(by - context, 0)
            x1, y1 = min(ex + context, width), min(ey + context, height)
            region = slide.read_region((x0, y0), 0, (x1 - x0, y1 - y0))
            rgb = np.asarray(region.convert("RGB"))
            labels = np.asarray(model.eval(rgb, **eval_kwargs)[0])
            found_xy, found_rings = labels_to_objects(
                labels, (x0, y0), (bx - x0, by - y0, ex - x0, ey - y0)
            )
            centroids.extend(found_xy)
            contours.extend(found_rings)

    if not centroids:
        return np.zeros((0, 2), dtype=np.int32), []
    xy = np.asarray(centroids, dtype=np.float64)
    inside = shapely.contains_xy(tissue, xy[:, 0], xy[:, 1])
    logger.info("Cellpose found %d nuclei inside tissue", int(inside.sum()))
    return (
        np.rint(xy[inside]).astype(np.int32),
        [ring for ring, keep in zip(contours, inside, strict=True) if keep],
    )
