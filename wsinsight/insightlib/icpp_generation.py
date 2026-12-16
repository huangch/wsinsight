"""KDE-guided, inferred paths starting outside an H-Plot base region."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import shutil
import tempfile
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay
from scipy.spatial import QhullError
from scipy.spatial import cKDTree
from tqdm import tqdm

from ..cancel import critical_section
from ..cancel import raise_if_cancelled
from ..uri_path import URIPath
from .insight_helpers import calculate_distance_to_border
from .insight_helpers import identify_border_cells
from .insight_helpers import identify_region_by_cell_function_enrichment
from .insight_helpers import k_hop_neighbors
from .insight_helpers import prune_edges

_logger = logging.getLogger(__name__)
_ALGORITHM = "base-kde-rk4-virtual-hplot-v2"


@dataclass(frozen=True)
class IcppSettings:
    max_neighbor_distance_um: float = 26.0
    k: int = 2
    n: int = 12
    r: float = 0.59
    bandwidth_um: float = 30.0
    grid_spacing_um: float = 5.0
    step_um: float = 5.0
    support_um: float = 40.0
    max_length_um: float = 500.0
    post_entry_um: float = 50.0
    profile_spacing_um: float = 10.0
    max_origins: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        positive = (
            self.max_neighbor_distance_um,
            self.bandwidth_um,
            self.grid_spacing_um,
            self.step_um,
            self.support_um,
            self.max_length_um,
            self.profile_spacing_um,
        )
        if not all(math.isfinite(x) and x > 0 for x in positive):
            raise ValueError("Distances and bandwidth must be finite and positive.")
        if not math.isfinite(self.post_entry_um) or self.post_entry_um < 0:
            raise ValueError("The post-entry distance must be finite and nonnegative.")
        if (
            self.k < 1
            or self.n < 1
            or not math.isfinite(self.r)
            or not 0 <= self.r <= 1
        ):
            raise ValueError("H-Plot requires k >= 1, n >= 1, and 0 <= r <= 1.")
        if self.max_origins is not None and self.max_origins < 1:
            raise ValueError("max-origins must be positive when supplied.")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative.")


@dataclass
class DensityField:
    origin_um: np.ndarray
    spacing_um: float
    gradient_x: np.ndarray
    gradient_y: np.ndarray

    def direction(self, point_um: np.ndarray) -> tuple[np.ndarray | None, str]:
        index = (point_um - self.origin_um) / self.spacing_um
        shape_xy = np.array(self.gradient_x.shape[::-1])
        if np.any(index < 0) or np.any(index > shape_xy - 1):
            return None, "kde_field_exit"
        x0, y0 = np.floor(index).astype(int)
        x1 = min(x0 + 1, self.gradient_x.shape[1] - 1)
        y1 = min(y0 + 1, self.gradient_x.shape[0] - 1)
        dx, dy = index - (x0, y0)

        def interpolate(grid: np.ndarray) -> float:
            return float(
                grid[y0, x0] * (1 - dx) * (1 - dy)
                + grid[y0, x1] * dx * (1 - dy)
                + grid[y1, x0] * (1 - dx) * dy
                + grid[y1, x1] * dx * dy
            )

        gradient = np.array(
            [interpolate(self.gradient_x), interpolate(self.gradient_y)]
        )
        norm = float(np.linalg.norm(gradient))
        if norm < 1e-8:
            return None, "gradient_stagnation"
        return gradient / norm, ""


@dataclass
class PathTrace:
    nodes_um: np.ndarray
    entry_arc_um: float | None
    termination: str
    detail: str = ""

    @property
    def arc_um(self) -> np.ndarray:
        lengths = np.linalg.norm(np.diff(self.nodes_um, axis=0), axis=1)
        return np.concatenate(([0.0], np.cumsum(lengths)))


def _boolean_column(cells: pd.DataFrame, name: str) -> np.ndarray:
    if name not in cells:
        raise ValueError(f"H-Plot cell output is missing {name!r}.")
    values = cells[name].astype("string").str.strip().str.lower()
    if values.isna().any() or not values.isin(("true", "false", "1", "0")).all():
        raise ValueError(f"H-Plot column {name!r} must contain boolean values.")
    return np.asarray(values.isin(("true", "1")).to_numpy(), dtype=bool)


def _triangulation_edges(
    triangulation: Delaunay, points_px: np.ndarray, max_edge_px: float
) -> pd.DataFrame:
    offsets, neighbors = triangulation.vertex_neighbor_vertices
    source = np.repeat(np.arange(len(points_px)), np.diff(offsets))
    target = np.asarray(neighbors)
    keep = source < target
    source, target = source[keep], target[keep]
    lengths = np.linalg.norm(points_px[source] - points_px[target], axis=1)
    return prune_edges(source, target, lengths, max_edge_px)


class VirtualHplot:
    """Apply the H-Plot neighborhood rule to a temporary spatial query point."""

    def __init__(
        self,
        points_px: np.ndarray,
        mpp: float,
        base: np.ndarray,
        triangulation: Delaunay,
        adjacency: csr_matrix,
        settings: IcppSettings,
    ) -> None:
        self.points_px = points_px
        self.points_um = points_px * mpp
        self.mpp = mpp
        self.base = base
        self.triangulation = triangulation
        self.adjacency = adjacency
        self.settings = settings
        self.tree = cKDTree(self.points_um)

    def _expand(
        self, seeds: np.ndarray, removed: set[tuple[int, int]], hops: int
    ) -> np.ndarray:
        reached = {int(i) for i in seeds}
        frontier = set(reached)
        for _ in range(hops):
            new: set[int] = set()
            for node in frontier:
                for other in self.adjacency[node].indices:
                    other = int(other)
                    edge = (min(node, other), max(node, other))
                    if edge not in removed and other not in reached:
                        new.add(other)
            reached.update(new)
            frontier = new
            if not frontier:
                break
        return np.array(sorted(reached), dtype=np.int64)

    def _cavity(
        self, point_um: np.ndarray, simplex: int
    ) -> tuple[np.ndarray, set[tuple[int, int]]] | None:
        simplices = self.triangulation.simplices
        neighbors = self.triangulation.neighbors

        def in_circle(index: int) -> bool | None:
            a, b, c = self.points_um[simplices[index]] - point_um
            orientation = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            squared = np.sum(np.array([a, b, c]) ** 2, axis=1)
            determinant = float(np.linalg.det(np.column_stack(([a, b, c], squared))))
            scale = float(squared.max()) ** 2
            if abs(determinant) <= 1e-9 * max(scale, 1e-300):
                return None
            return bool(determinant * orientation > 0)

        cavity = {simplex}
        queue = [simplex]
        rejected: set[int] = set()
        while queue:
            current = queue.pop()
            for neighbor in neighbors[current]:
                neighbor = int(neighbor)
                if neighbor < 0 or neighbor in cavity or neighbor in rejected:
                    continue
                inside = in_circle(neighbor)
                if inside is None:
                    return None
                if inside:
                    cavity.add(neighbor)
                    queue.append(neighbor)
                else:
                    rejected.add(neighbor)

        rim: set[int] = set()
        removed: set[tuple[int, int]] = set()
        for triangle in cavity:
            vertices = simplices[triangle]
            for opposite in range(3):
                a = int(vertices[(opposite + 1) % 3])
                b = int(vertices[(opposite + 2) % 3])
                edge = (min(a, b), max(a, b))
                if int(neighbors[triangle, opposite]) in cavity:
                    removed.add(edge)
                else:
                    rim.update(edge)
        candidates = np.array(sorted(rim), dtype=np.int64)
        distances = np.linalg.norm(self.points_um[candidates] - point_um, axis=1)
        return candidates[distances < self.settings.max_neighbor_distance_um], removed

    def _fallback_neighborhood(self, point_um: np.ndarray) -> np.ndarray | None:
        points_px = np.vstack((self.points_px, point_um / self.mpp))
        try:
            augmented = Delaunay(points_px)
        except QhullError:
            return None
        offsets, neighbors = augmented.vertex_neighbor_vertices
        query = len(self.points_px)
        reached = {query}
        frontier = {query}
        for _ in range(self.settings.k):
            new: set[int] = set()
            for node in frontier:
                linked = neighbors[offsets[node] : offsets[node + 1]]
                distances = np.linalg.norm(
                    (points_px[linked] - points_px[node]) * self.mpp, axis=1
                )
                new.update(
                    int(i)
                    for i in linked[distances < self.settings.max_neighbor_distance_um]
                    if int(i) not in reached
                )
            reached.update(new)
            frontier = new
            if not frontier:
                break
        reached.discard(query)
        return np.array(sorted(reached), dtype=np.int64)

    def neighborhood(self, point_um: np.ndarray) -> tuple[np.ndarray | None, str]:
        coincident = self.tree.query_ball_point(point_um, r=1e-6)
        if len(coincident) > 1:
            return None, "duplicate_cell_centers"
        if coincident:
            return self._expand(np.asarray(coincident), set(), self.settings.k), ""

        simplex = int(self.triangulation.find_simplex(point_um / self.mpp))
        if simplex < 0:
            return None, "outside_delaunay_hull"
        cavity = self._cavity(point_um, simplex)
        if cavity is None:
            reached = self._fallback_neighborhood(point_um)
            if reached is None:
                return None, "degenerate_query_insertion"
        else:
            seeds, removed = cavity
            reached = self._expand(seeds, removed, self.settings.k - 1)
        if not len(reached):
            return None, "no_query_edges_within_limit"
        return reached, ""

    def member(self, point_um: np.ndarray) -> tuple[bool | None, str]:
        neighbors, reason = self.neighborhood(point_um)
        if neighbors is None:
            return None, reason
        return bool(
            len(neighbors) >= self.settings.n
            and float(self.base[neighbors].mean()) >= self.settings.r
        ), ""

    def supports(self, start: np.ndarray, end: np.ndarray) -> bool:
        length = float(np.linalg.norm(end - start))
        intervals = max(1, math.ceil(length / 2.5))
        points = start + np.linspace(0.0, 1.0, intervals + 1)[:, None] * (end - start)
        return bool(
            np.all(self.tree.query(points, workers=1)[0] <= self.settings.support_um)
        )


def prepare_hplot(
    cells: pd.DataFrame, mpp: float, settings: IcppSettings
) -> tuple[VirtualHplot, np.ndarray, np.ndarray, list[str], np.ndarray]:
    required = {"center_x", "center_y", "signed_distance_to_border"}
    missing = required - set(cells.columns)
    if missing:
        raise ValueError(f"H-Plot cell output is missing columns: {sorted(missing)}.")
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError("The slide's recorded microns-per-pixel must be positive.")
    points_px = cells[["center_x", "center_y"]].to_numpy(dtype=float)
    if len(points_px) < 3 or not np.isfinite(points_px).all():
        raise ValueError("At least three finite cell centers are required.")
    base = _boolean_column(cells, "is_base_type")
    target = _boolean_column(cells, "is_target_type")
    if not base.any():
        raise ValueError("No base-type cells are present in the H-Plot output.")
    prob_columns = [name for name in cells.columns if name.startswith("prob_")]
    if not prob_columns:
        raise ValueError("H-Plot cell output has no prob_* cell-type columns.")
    probabilities = cells[prob_columns].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("Cell-type probabilities must all be finite.")
    labels = probabilities.argmax(axis=1)
    class_names = [name.removeprefix("prob_") for name in prob_columns]
    if any(not name for name in class_names) or len(set(class_names)) != len(
        class_names
    ):
        raise ValueError(
            "Cell-type probability column names must be nonempty and unique."
        )

    try:
        triangulation = Delaunay(points_px)
    except QhullError as exc:
        raise ValueError(f"Cannot triangulate the H-Plot cell centers: {exc}") from exc
    edges = _triangulation_edges(
        triangulation, points_px, settings.max_neighbor_distance_um / mpp
    )
    neighbor_lists, adjacency, reachability = k_hop_neighbors(
        len(cells), edges, settings.k
    )
    region_df = pd.DataFrame({"is_base_type": base})
    region_df = identify_region_by_cell_function_enrichment(
        neighbor_lists, region_df, settings.n, settings.r, Mk_sparse=reachability
    )
    region_df = identify_border_cells(region_df, {}, A_sparse=adjacency)
    if not region_df["is_base_border"].any():
        raise ValueError("H-Plot has no base-region border for these settings.")
    region_df = calculate_distance_to_border(region_df, {}, A_sparse=adjacency)
    recorded = pd.to_numeric(
        cells["signed_distance_to_border"], errors="raise"
    ).to_numpy(dtype=float)
    computed = region_df["signed_distance_to_border"].to_numpy(dtype=float)
    if not np.array_equal(recorded, computed, equal_nan=True):
        raise ValueError(
            "The H-Plot cell output does not match the ICPP graph/region settings. "
            "Use the same --k, --n, --r, and --max-neighbor-distance as H-Plot."
        )
    region = region_df["is_base_region"].to_numpy(dtype=bool)
    graph = VirtualHplot(points_px, mpp, base, triangulation, adjacency, settings)
    return graph, region, target, class_names, labels


def build_density_field(graph: VirtualHplot) -> DensityField:
    settings = graph.settings
    points = graph.points_um
    margin = 4 * settings.bandwidth_um + 2 * settings.grid_spacing_um
    origin = np.floor((points.min(axis=0) - margin) / settings.grid_spacing_um)
    origin *= settings.grid_spacing_um
    upper = points.max(axis=0) + margin
    nx, ny = (
        np.ceil((upper - origin) / settings.grid_spacing_um).astype(int) + 1
    ).tolist()
    indices = np.floor((points - origin) / settings.grid_spacing_um + 0.5).astype(int)
    counts = np.zeros((ny, nx), dtype=float)
    base_indices = indices[graph.base]
    np.add.at(counts, (base_indices[:, 1], base_indices[:, 0]), 1.0)
    density = ndimage.gaussian_filter(
        counts, settings.bandwidth_um / settings.grid_spacing_um, mode="constant"
    )
    density *= 1e6 / settings.grid_spacing_um**2
    gradient_y, gradient_x = np.gradient(density, settings.grid_spacing_um)
    return DensityField(origin, settings.grid_spacing_um, gradient_x, gradient_y)


def trace_path(
    start_um: np.ndarray, graph: VirtualHplot, field: DensityField
) -> PathTrace:
    settings = graph.settings
    current = np.asarray(start_um, dtype=float).copy()
    nodes = [current.copy()]
    traveled = 0.0
    entry: float | None = None
    start_member, reason = graph.member(current)
    if start_member is None:
        return PathTrace(np.asarray(nodes), None, "invalid_neighborhood", reason)
    if start_member:
        raise ValueError("An ICPP origin is inside the H-Plot base region.")

    while traveled < settings.max_length_um - 1e-8:
        raise_if_cancelled()
        remaining = settings.max_length_um - traveled
        if entry is not None:
            remaining = min(remaining, entry + settings.post_entry_um - traveled)
            if remaining <= 1e-8:
                return PathTrace(np.asarray(nodes), entry, "post_entry_target")
        step = min(settings.step_um, remaining)
        k1, reason = field.direction(current)
        if k1 is None:
            return PathTrace(np.asarray(nodes), entry, reason)
        k2, reason = field.direction(current + 0.5 * step * k1)
        if k2 is None:
            return PathTrace(np.asarray(nodes), entry, reason)
        k3, reason = field.direction(current + 0.5 * step * k2)
        if k3 is None:
            return PathTrace(np.asarray(nodes), entry, reason)
        k4, reason = field.direction(current + step * k3)
        if k4 is None:
            return PathTrace(np.asarray(nodes), entry, reason)
        proposed = current + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if not graph.supports(current, proposed):
            return PathTrace(np.asarray(nodes), entry, "observation_support_exit")
        inside, reason = graph.member(proposed)
        if inside is None:
            return PathTrace(np.asarray(nodes), entry, "invalid_neighborhood", reason)
        crossing = entry is None and inside
        if crossing:
            outside, inside_point = current, proposed
            for _ in range(5):
                middle = (outside + inside_point) / 2
                is_inside, reason = graph.member(middle)
                if is_inside is None:
                    return PathTrace(
                        np.asarray(nodes), entry, "invalid_neighborhood", reason
                    )
                if is_inside:
                    inside_point = middle
                else:
                    outside = middle
            proposed = inside_point

        length = float(np.linalg.norm(proposed - current))
        if length <= 1e-8 and not crossing:
            return PathTrace(np.asarray(nodes), entry, "gradient_stagnation")
        if length > 1e-8:
            nodes.append(proposed.copy())
            traveled += length
            current = proposed
        if crossing:
            entry = traveled
            if settings.post_entry_um == 0:
                return PathTrace(np.asarray(nodes), entry, "post_entry_target")
        if entry is not None and traveled >= entry + settings.post_entry_um - 1e-8:
            return PathTrace(np.asarray(nodes), entry, "post_entry_target")
        elif (
            not crossing
            and len(nodes) > 4
            and min(np.linalg.norm(current - previous) for previous in nodes[-4:-1])
            < min(0.5, 0.1 * step)
        ):
            return PathTrace(np.asarray(nodes), entry, "local_loop")
    return PathTrace(np.asarray(nodes), entry, "max_arc_length")


def profile_positions(trace: PathTrace, spacing_um: float) -> np.ndarray:
    length = float(trace.arc_um[-1])
    anchor = trace.entry_arc_um
    if anchor is None:
        positions = np.arange(length, -1e-9, -spacing_um)[::-1]
        if positions[0] > 1e-6:
            positions = np.r_[0.0, positions]
    else:
        before = np.arange(anchor, -1e-9, -spacing_um)[::-1]
        after = np.arange(anchor, length + 1e-9, spacing_um)
        positions = np.unique(np.r_[before, after])
        if length - positions[-1] > 1e-6:
            positions = np.r_[positions, length]
    return positions


def _sha256(path: Path | URIPath) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            raise_if_cancelled()
            digest.update(block)
    return digest.hexdigest()


def _fate(trace: PathTrace) -> str:
    if trace.entry_arc_um is not None:
        return "entered_base_region"
    if trace.termination in {"gradient_stagnation", "local_loop"}:
        return "arrested_outside"
    return "censored_outside"


def _write_slide(
    folder: Path,
    slide_id: str,
    graph: VirtualHplot,
    region: np.ndarray,
    target: np.ndarray,
    class_names: list[str],
    labels: np.ndarray,
) -> dict[str, int]:
    settings = graph.settings
    origins = np.flatnonzero(target & ~region)
    eligible_count = len(origins)
    if settings.max_origins is not None and len(origins) > settings.max_origins:
        rng = np.random.default_rng(settings.seed)
        origins = np.sort(rng.choice(origins, size=settings.max_origins, replace=False))
    field = build_density_field(graph) if len(origins) else None
    node_fields = ["slide_id", "cell_index", "node_index", "arc_um", "x_um", "y_um"]
    profile_fields = [
        "slide_id",
        "cell_index",
        "arc_um",
        "signed_boundary_arc_um",
        "distance_to_end_um",
        "x_um",
        "y_um",
        "neighborhood_valid",
        "neighborhood_failure",
        "neighborhood_size",
        "is_base_region",
        *[f"prop_{name}" for name in class_names],
    ]
    summary_fields = [
        "slide_id",
        "cell_index",
        "origin_x_um",
        "origin_y_um",
        "fate",
        "termination",
        "termination_detail",
        "boundary_crossing_arc_um",
        "arc_length_um",
        "post_entry_arc_um",
        "profile_points",
        "invalid_profile_points",
    ]
    entered = 0
    with (
        (folder / "nodes.csv").open("w", encoding="utf-8", newline="") as node_file,
        (folder / "profiles.csv").open(
            "w", encoding="utf-8", newline=""
        ) as profile_file,
        (folder / "paths.csv").open("w", encoding="utf-8", newline="") as summary_file,
    ):
        node_writer = csv.DictWriter(node_file, fieldnames=node_fields)
        profile_writer = csv.DictWriter(profile_file, fieldnames=profile_fields)
        summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
        for writer in (node_writer, profile_writer, summary_writer):
            writer.writeheader()
        for origin_index in tqdm(origins, desc=f"ICPP {slide_id}", unit="path"):
            raise_if_cancelled()
            assert field is not None
            trace = trace_path(graph.points_um[origin_index], graph, field)
            arc = trace.arc_um
            length = float(arc[-1])
            if trace.entry_arc_um is not None:
                entered += 1
            for node_index, (distance, point) in enumerate(
                zip(arc, trace.nodes_um, strict=True)
            ):
                node_writer.writerow(
                    {
                        "slide_id": slide_id,
                        "cell_index": int(origin_index),
                        "node_index": node_index,
                        "arc_um": float(distance),
                        "x_um": float(point[0]),
                        "y_um": float(point[1]),
                    }
                )
            positions = profile_positions(trace, settings.profile_spacing_um)
            sampled = np.column_stack(
                [
                    np.interp(positions, arc, trace.nodes_um[:, axis])
                    for axis in range(2)
                ]
            )
            invalid = 0
            for distance, point in zip(positions, sampled, strict=True):
                neighbors, reason = graph.neighborhood(point)
                valid = neighbors is not None
                row: dict[str, Any] = {
                    "slide_id": slide_id,
                    "cell_index": int(origin_index),
                    "arc_um": float(distance),
                    "signed_boundary_arc_um": (
                        float(trace.entry_arc_um - distance)
                        if trace.entry_arc_um is not None
                        else None
                    ),
                    "distance_to_end_um": float(length - distance),
                    "x_um": float(point[0]),
                    "y_um": float(point[1]),
                    "neighborhood_valid": valid,
                    "neighborhood_failure": reason,
                    "neighborhood_size": len(neighbors) if neighbors is not None else 0,
                    "is_base_region": None,
                }
                if neighbors is not None:
                    counts = np.bincount(labels[neighbors], minlength=len(class_names))
                    row["is_base_region"] = bool(
                        len(neighbors) >= settings.n
                        and float(graph.base[neighbors].mean()) >= settings.r
                    )
                    row.update(
                        {
                            f"prop_{name}": float(counts[index] / len(neighbors))
                            for index, name in enumerate(class_names)
                        }
                    )
                else:
                    invalid += 1
                profile_writer.writerow(row)
            summary_writer.writerow(
                {
                    "slide_id": slide_id,
                    "cell_index": int(origin_index),
                    "origin_x_um": float(graph.points_um[origin_index, 0]),
                    "origin_y_um": float(graph.points_um[origin_index, 1]),
                    "fate": _fate(trace),
                    "termination": trace.termination,
                    "termination_detail": trace.detail,
                    "boundary_crossing_arc_um": trace.entry_arc_um,
                    "arc_length_um": length,
                    "post_entry_arc_um": (
                        length - trace.entry_arc_um
                        if trace.entry_arc_um is not None
                        else None
                    ),
                    "profile_points": len(positions),
                    "invalid_profile_points": invalid,
                }
            )
    return {
        "eligible_origins": eligible_count,
        "paths": len(origins),
        "entered": entered,
    }


def icpp_slide(
    results_dir: URIPath,
    slide_id: str,
    mpp: float,
    settings: IcppSettings,
    *,
    overwrite: bool = False,
) -> dict[str, int]:
    """Trace one slide and publish complete, resumable per-slide CSV outputs."""
    cells_path = results_dir / "hplot-outputs-csv" / "cells" / f"{slide_id}.csv"
    if not cells_path.exists():
        raise ValueError(f"H-Plot cells not found for {slide_id}: {cells_path}")
    output_root = results_dir / "icpp-outputs-csv"
    outputs = {
        kind: output_root / kind / f"{slide_id}.csv"
        for kind in ("paths", "nodes", "profiles")
    }
    manifest_path = output_root / "metadata" / f"{slide_id}.json"
    signature = {
        "algorithm": _ALGORITHM,
        "hplot_cells_sha256": _sha256(cells_path),
        "mpp": mpp,
        "settings": asdict(settings),
    }
    existing = manifest_path.exists() or any(path.exists() for path in outputs.values())
    if existing and not overwrite:
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid ICPP metadata for {slide_id}; use --overwrite."
                )
            counts = metadata.get("counts")
            output_hashes = metadata.get("output_sha256")
            count_keys = ("eligible_origins", "paths", "entered")
            if (
                metadata.get("status") == "complete"
                and metadata.get("signature") == signature
                and isinstance(counts, dict)
                and all(
                    isinstance(counts.get(key), int)
                    and not isinstance(counts.get(key), bool)
                    and counts[key] >= 0
                    for key in count_keys
                )
                and counts["entered"] <= counts["paths"] <= counts["eligible_origins"]
                and isinstance(output_hashes, dict)
                and all(
                    path.exists() and _sha256(path) == output_hashes.get(kind)
                    for kind, path in outputs.items()
                )
            ):
                _logger.info("Reusing complete ICPP outputs for %s.", slide_id)
                return {key: int(counts[key]) for key in count_keys}
        raise ValueError(
            f"ICPP outputs for {slide_id} are incomplete or do not match the inputs/settings; "
            "pass --overwrite to recompute them."
        )

    with cells_path.open("r", encoding="utf-8") as stream:
        cells = pd.read_csv(stream)
    graph, region, target, names, labels = prepare_hplot(cells, mpp, settings)
    with tempfile.TemporaryDirectory(prefix="wsinsight-icpp-") as temporary:
        folder = Path(temporary)
        counts = _write_slide(folder, slide_id, graph, region, target, names, labels)
        raise_if_cancelled()
        hashes = {kind: _sha256(folder / f"{kind}.csv") for kind in outputs}
        for path in (*outputs.values(), manifest_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        with critical_section(f"saving ICPP outputs for {slide_id}"):
            with manifest_path.open("w", encoding="utf-8") as stream:
                json.dump(
                    {"status": "writing", "signature": signature}, stream, indent=2
                )
            for kind, destination in outputs.items():
                with (folder / f"{kind}.csv").open("rb") as source:
                    with destination.open("wb") as target_stream:
                        shutil.copyfileobj(source, target_stream)
            with manifest_path.open("w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "status": "complete",
                        "signature": signature,
                        "counts": counts,
                        "output_sha256": hashes,
                    },
                    stream,
                    indent=2,
                )
        raise_if_cancelled()
    return counts
