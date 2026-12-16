"""IED-Profiling: inflamed / excluded / desert phenotypes along an H-Plot border.

IED-Profiling shares the ICP-Profiling path engine (base-cell KDE, RK4 tracing,
virtual H-Plot neighborhoods); only the origins differ.  Each slide is profiled
from anchors on the base-region border (H-Plot layer 0, thinned to one per
``anchor_spacing_um`` grid cell, at most ``max_anchors``).  From every anchor
the base-cell density is ascended into the base region to its natural end
(density maximum or loop; at most ``inside_um`` if set) and descended out of it
to its natural end (at most ``outside_um`` if set); the virtual neighborhood is sampled
every ``profile_spacing_um``.  Per anchor and side (position <= 0 inside,
> 0 outside) the union of neighborhood cells gives the target count ``k``, the
non-base count ``nb`` and the total ``n``.

Cell labels are permuted over the fixed cell positions to build a label-free,
outcome-free null (``n_permutations`` per slide):

* ``nb``  - non-base labels permuted within the inside (layer <= 0) and the
  outside (layer > 0) separately, which keeps the inside/outside gradient;
* ``nbg`` - non-base labels permuted over the whole slide;
* ``all`` - all labels permuted within each compartment.

Local scores per anchor, with smoothed proportions p~ = (k + 0.5) / (n + 1):

* I_score = p~(k_in, n_in)                       (target / all cells inside)
* E_score = p~_out / (p~_in + p~_out)             (target / non-base cells)
* D_score = 1 - max(p~_in, p~_out)               (target / non-base cells)

Anchor labels (IED rule v2, applied in order, ``classify``): U if either side
has fewer than ``min_cells`` non-base cells; I if I_score > tau_I; E if
E_score > tau_E and the outside is not target-scarce (D_score <= tau_D); D if
D_score > tau_D; M otherwise.  tau_I is the ``q_high`` quantile of I_score
under ``all``; tau_E (``q_high``) and tau_D (``q_mid``) are quantiles of
E_score and D_score under ``nbg``.  Quantiles give every patient equal weight;
CIs come from a patient bootstrap.

Global-IED summarises each slide (``slide_summary``): global_I/D_score are the
mean local scores of determinate anchors, global_E_score the mean over
determinate non-D anchors, global_<X>_label the fraction of determinate
anchors labelled X and global_label the most frequent label.  Patients take
the equal-weight mean over their slides.

The excluded phenotype is defined by CD8 T cells.  When the target class pools
all lymphocytes or inflammatory nuclei, as H&E classifiers do, E measures an
inside/outside lymphocyte gradient rather than CD8 exclusion.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from scipy.sparse import csr_matrix

from ..cancel import critical_section
from ..cancel import raise_if_cancelled
from ..uri_path import URIPath
from .icpp_generation import IcppSettings
from .icpp_generation import VirtualHplot
from .icpp_generation import _sha256
from .icpp_generation import prepare_hplot

_logger = logging.getLogger(__name__)

_ALGORITHM = "iedp-border-kde-rk4-virtual-hplot-v1"
_LAYER_COLUMN = "signed_distance_to_border"
_OUTPUT_KINDS = ("anchors", "null", "profiles")
# The order fixes the random stream shared by the three null variants.
NULL_VARIANTS = ("all", "nb", "nbg")
LABELS = ("I", "E", "D", "M")
TERMINATIONS = np.array(
    [
        "max_distance",
        "kde_local_max",
        "kde_local_min",
        "gradient_stagnation",
        "support_exit",
        "field_exit",
        "local_loop",
    ]
)
_BASE, _TARGET, _OTHER = 0, 1, 2


@dataclass(frozen=True)
class IedpSettings:
    # Graph defaults match H-Plot; the 10-um bandwidth was calibrated on TIGER tumour borders.
    max_neighbor_distance_um: float = 26.0
    k: int = 2
    n: int = 12
    r: float = 0.59
    bandwidth_um: float = 10.0
    grid_spacing_um: float = 5.0
    step_um: float = 5.0
    support_um: float = 40.0
    inside_um: float | None = None
    outside_um: float | None = None
    # Outward only: where |grad KDE| < ratio * |grad KDE| at the anchor, keep the previous heading.
    outside_coast_ratio: float | None = None
    profile_spacing_um: float = 10.0
    anchor_spacing_um: float = 25.0
    max_anchors: int | None = 500
    n_permutations: int = 20
    target_types: tuple[str, ...] = ()
    seed: int = 42

    def __post_init__(self) -> None:
        positive = [self.anchor_spacing_um]
        positive.extend(
            length for length in (self.inside_um, self.outside_um) if length is not None
        )
        if not all(math.isfinite(x) and x > 0 for x in positive):
            raise ValueError(
                "Path lengths and anchor spacing must be finite and positive."
            )
        if self.outside_coast_ratio is not None and not (
            math.isfinite(self.outside_coast_ratio) and self.outside_coast_ratio > 0
        ):
            raise ValueError("outside-coast-ratio must be finite and positive.")
        if self.max_anchors is not None and self.max_anchors < 1:
            raise ValueError("max-anchors must be positive when supplied.")
        if self.n_permutations < 1:
            raise ValueError("n-permutations must be positive.")
        self.graph_settings()

    def graph_settings(self) -> IcppSettings:
        """The H-Plot graph and path settings shared with ICP-Profiling."""
        return IcppSettings(
            max_neighbor_distance_um=self.max_neighbor_distance_um,
            k=self.k,
            n=self.n,
            r=self.r,
            bandwidth_um=self.bandwidth_um,
            grid_spacing_um=self.grid_spacing_um,
            step_um=self.step_um,
            support_um=self.support_um,
            profile_spacing_um=self.profile_spacing_um,
            seed=self.seed,
        )


@dataclass(frozen=True)
class ThresholdSettings:
    min_cells: int = 5
    q_high: float = 0.95
    q_mid: float = 0.50
    n_boot: int = 200
    seed: int = 42

    def __post_init__(self) -> None:
        if self.min_cells < 1:
            raise ValueError("min-cells must be positive.")
        if not (0 < self.q_mid < 1 and 0 < self.q_high < 1):
            raise ValueError("Null quantiles must lie strictly between 0 and 1.")
        if self.n_boot < 0:
            raise ValueError("n-boot must be nonnegative.")


class DensityGrid:
    """Base-cell KDE, its gradient and the distance to the nearest cell, on one grid.

    Bilinear lookups use ``grid_sample`` so that all anchors are traced as one batch.
    """

    def __init__(
        self,
        base_um: np.ndarray,
        all_um: np.ndarray,
        settings: IedpSettings,
        device: str = "cpu",
    ) -> None:
        spacing = settings.grid_spacing_um
        margin = 4 * settings.bandwidth_um + 2 * spacing
        lower = np.minimum(base_um.min(0), all_um.min(0)) - margin
        upper = np.maximum(base_um.max(0), all_um.max(0)) + margin
        origin = np.floor(lower / spacing) * spacing
        nx, ny = (np.ceil((upper - origin) / spacing).astype(int) + 1).tolist()

        def index(points: np.ndarray) -> np.ndarray:
            return np.floor((points - origin) / spacing + 0.5).astype(int)

        counts = np.zeros((ny, nx))
        base_index = index(base_um)
        np.add.at(counts, (base_index[:, 1], base_index[:, 0]), 1.0)
        density = ndimage.gaussian_filter(
            counts, settings.bandwidth_um / spacing, mode="constant"
        )
        density *= 1e6 / spacing**2
        gradient_y, gradient_x = np.gradient(density, spacing)
        occupied = np.zeros((ny, nx), dtype=bool)
        all_index = index(all_um)
        occupied[all_index[:, 1], all_index[:, 0]] = True
        distance = ndimage.distance_transform_edt(~occupied) * spacing
        self.spacing = spacing
        self.shape = (ny, nx)
        self.device = device
        self.grid = torch.as_tensor(
            np.stack([density, gradient_x, gradient_y, distance])[None],
            dtype=torch.float64,
            device=device,
        )
        self.origin = torch.as_tensor(origin, dtype=torch.float64, device=device)

    def sample(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(n, 2) µm -> values (n, 4) [density, gx, gy, distance] and an inside mask."""
        index = (points - self.origin) / self.spacing
        ny, nx = self.shape
        inside = (
            (index[:, 0] >= 0)
            & (index[:, 0] <= nx - 1)
            & (index[:, 1] >= 0)
            & (index[:, 1] <= ny - 1)
        )
        normalized = torch.stack(
            [2 * index[:, 0] / (nx - 1) - 1, 2 * index[:, 1] / (ny - 1) - 1], -1
        )
        values = torch.nn.functional.grid_sample(
            self.grid, normalized[None, None], mode="bilinear", align_corners=True
        )
        return values[0, :, 0].T, inside


def trace_batch(
    start_um: np.ndarray,
    sign: int,
    max_um: float | None,
    field: DensityGrid,
    settings: IedpSettings,
    coast_ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched RK4 ascent (``sign=+1``) or descent (``sign=-1``) of the base KDE.

    Returns nodes (n, T, 2) with rows after the stop repeating the last node,
    the number of moves, termination codes (indices into ``TERMINATIONS``) and
    arc lengths.  The arrest rules follow ICP-Profiling: zero gradient, leaving
    the field, a node farther than ``support_um`` from any cell, or a new node
    within min(0.5 µm, 0.1 step) of one of the previous three nodes.  A path
    also stops when the density stops increasing (ascent) or decreasing
    (descent), and reaches ``max_distance`` within 0.1 step of ``max_um``
    (no length limit when ``max_um`` is None).

    With ``coast_ratio``, a path whose local gradient norm falls below
    ``coast_ratio`` times the norm at its start keeps its previous heading
    (a straight step) instead of following the noisy gradient; the density,
    stagnation and loop arrests are skipped for such steps.  Only the hard
    arrests (``support_exit``, ``field_exit``, ``max_distance``) apply, plus
    ``kde_local_max``/``kde_local_min`` once the gradient recovers and points
    back against the heading (another base-cell cluster ahead).
    """
    device = field.device
    step_um = settings.step_um
    current = torch.as_tensor(start_um, dtype=torch.float64, device=device).clone()
    count = len(current)
    values, inside = field.sample(current)
    density = values[:, 0]
    termination = torch.full((count,), -1, dtype=torch.int64, device=device)
    termination[~inside] = 5
    alive = inside.clone()
    arc = torch.zeros(count, dtype=torch.float64, device=device)
    moves = torch.zeros(count, dtype=torch.int64, device=device)
    nodes = [current.clone()]
    coasting = coast_ratio is not None
    if coasting:
        floor = coast_ratio * values[:, 1:3].norm(dim=1)
        heading = torch.zeros_like(current)
        has_heading = torch.zeros(count, dtype=torch.bool, device=device)
        coasted = torch.zeros(count, dtype=torch.bool, device=device)

    def direction(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sampled, ok = field.sample(points)
        gradient = sampled[:, 1:3]
        norm = gradient.norm(dim=1)
        return sign * gradient / norm.clamp_min(1e-12)[:, None], ok & (norm > 1e-8)

    limit = math.inf if max_um is None else max_um
    iterations = (
        itertools.count()
        if max_um is None
        else range(int(np.ceil(2 * max_um / step_um)) + 1)
    )
    for _ in iterations:
        if not bool(alive.any()):
            break
        h = (limit - arc).clamp(max=step_um)[:, None]
        k1, ok1 = direction(current)
        k2, ok2 = direction(current + 0.5 * h * k1)
        k3, ok3 = direction(current + 0.5 * h * k2)
        k4, ok4 = direction(current + h * k3)
        proposal = current + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        resolved = ok1 & ok2 & ok3 & ok4
        low = torch.zeros(count, dtype=torch.bool, device=device)
        reversal = low
        if coasting:
            norm = field.sample(current)[0][:, 1:3].norm(dim=1)
            low = has_heading & ((norm < floor) | ~resolved)
            reversal = coasted & ~low & ((k1 * heading).sum(dim=1) < 0)
            proposal = torch.where(low[:, None], current + h * heading, proposal)
        proposed, proposal_inside = field.sample(proposal)
        step = (proposal - current).norm(dim=1)
        worse = proposed[:, 0] < density if sign > 0 else proposed[:, 0] > density
        extremum = 1 if sign > 0 else 2
        conditions = (
            (reversal, extremum),
            (~resolved & ~low, 3),
            (~proposal_inside, 5),
            (proposed[:, 3] > settings.support_um, 4),
            (worse & ~low, extremum),
            (step <= 1e-8, 3),
        )
        stop = torch.zeros(count, dtype=torch.bool, device=device)
        for condition, code in conditions:
            hit = alive & ~stop & condition
            termination[hit] = code
            stop |= hit
        move = alive & ~stop
        current = torch.where(move[:, None], proposal, current)
        density = torch.where(move, proposed[:, 0], density)
        arc = arc + torch.where(move, step, torch.zeros_like(step))
        moves += move.long()
        if coasting:
            heading = torch.where(
                move[:, None],
                (proposal - nodes[-1]) / step.clamp_min(1e-12)[:, None],
                heading,
            )
            has_heading |= move
            coasted |= move & low
        if len(nodes) >= 4:
            previous = torch.stack(nodes[-3:], 1)
            near = (previous - current[:, None]).norm(dim=2).min(
                1
            ).values < torch.clamp(0.1 * h[:, 0], max=0.5)
        else:
            near = torch.zeros(count, dtype=torch.bool, device=device)
        done = move & (arc >= limit - 0.1 * step_um)
        loop = move & ~done & near & ~low
        termination[done] = 0
        termination[loop] = 6
        alive = move & ~done & ~loop
        nodes.append(current.clone())
    termination[termination < 0] = 0
    return (
        torch.stack(nodes, 1).cpu().numpy(),
        moves.cpu().numpy(),
        termination.cpu().numpy(),
        arc.cpu().numpy(),
    )


def _sample_points(
    nodes: np.ndarray, spacing_um: float
) -> tuple[np.ndarray, np.ndarray, float]:
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
    positions = np.arange(0.0, arc[-1] + 1e-9, spacing_um)
    points = np.column_stack([np.interp(positions, arc, nodes[:, a]) for a in range(2)])
    return positions, points, float(arc[-1])


def _thin(
    points_um: np.ndarray, candidates: np.ndarray, spacing_um: float, rng
) -> np.ndarray:
    key = np.floor(points_um[candidates] / spacing_um).astype(np.int64)
    order = rng.permutation(len(candidates))
    _, first = np.unique(key[order], axis=0, return_index=True)
    return np.sort(candidates[order[first]])


def _locate(graph: VirtualHplot, points_um: np.ndarray) -> np.ndarray:
    return graph.triangulation.find_simplex(points_um / graph.mpp)


def neighborhoods(
    graph: VirtualHplot, points_um: np.ndarray
) -> list[np.ndarray | None]:
    """``VirtualHplot.neighborhood`` for many query points (None where it fails)."""
    adjacency = csr_matrix(graph.adjacency)
    pointer, indices = adjacency.indptr, adjacency.indices

    def expand(seeds, removed, hops):
        reached = {int(i) for i in seeds}
        frontier = set(reached)
        for _ in range(hops):
            new: set[int] = set()
            for node in frontier:
                for other in indices[pointer[node] : pointer[node + 1]].tolist():
                    edge = (min(node, other), max(node, other))
                    if edge not in removed and other not in reached:
                        new.add(other)
            reached.update(new)
            frontier = new
            if not frontier:
                break
        return np.array(sorted(reached), dtype=np.int64)

    hops = graph.settings.k
    simplices = _locate(graph, points_um)
    coincident = graph.tree.query_ball_point(points_um, r=1e-6)
    out: list[np.ndarray | None] = []
    for point, simplex, same in zip(points_um, simplices, coincident, strict=True):
        if len(same) > 1:
            out.append(None)
        elif same:
            out.append(expand(np.asarray(same), set(), hops))
        elif simplex < 0:
            out.append(None)
        else:
            cavity = graph._cavity(point, int(simplex))
            if cavity is None:
                reached = graph._fallback_neighborhood(point)
            else:
                reached = expand(cavity[0], cavity[1], hops - 1)
            out.append(reached if reached is not None and len(reached) else None)
    return out


def _target_mask(
    labels: np.ndarray,
    class_names: list[str],
    hplot_target: np.ndarray,
    target_types: tuple[str, ...],
) -> np.ndarray:
    if not target_types:
        return hplot_target
    unknown = sorted(set(target_types) - set(class_names))
    if unknown:
        raise ValueError(
            f"Unknown target types {unknown}; available classes: {class_names}."
        )
    ids = [class_names.index(name) for name in target_types]
    return np.isin(labels, ids)


def _layer(cells: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(cells[_LAYER_COLUMN], errors="raise").to_numpy(dtype=float)


def profile_cells(
    cells: pd.DataFrame,
    mpp: float,
    settings: IedpSettings,
    *,
    slide_id: str = "",
    device: str = "cpu",
) -> dict[str, pd.DataFrame]:
    """Profile one slide's H-Plot cells; returns the anchor, null and profile tables."""
    graph, _, hplot_target, class_names, labels = prepare_hplot(
        cells, mpp, settings.graph_settings()
    )
    points = graph.points_um
    layer = _layer(cells)
    base = graph.base
    target = _target_mask(labels, class_names, hplot_target, settings.target_types)
    code = np.where(base, _BASE, np.where(target, _TARGET, _OTHER)).astype(np.int64)

    rng = np.random.default_rng(settings.seed)
    anchors = _thin(points, np.flatnonzero(layer == 0), settings.anchor_spacing_um, rng)
    if settings.max_anchors is not None and len(anchors) > settings.max_anchors:
        anchors = np.sort(rng.choice(anchors, settings.max_anchors, replace=False))
    if not len(anchors):
        raise ValueError(
            "H-Plot has no border cells (layer 0) to anchor IED-Profiling."
        )
    field = DensityGrid(points[base], points, settings, device)
    traced = {
        side: trace_batch(points[anchors], sign, length, field, settings, coast)
        for side, sign, length, coast in (
            (-1, 1, settings.inside_um, None),
            (1, -1, settings.outside_um, settings.outside_coast_ratio),
        )
    }

    rows, query_anchor, query_position, query_points = [], [], [], []
    for a, cell in enumerate(anchors):
        row: dict[str, Any] = {
            "slide_id": slide_id,
            "anchor": a,
            "cell_index": int(cell),
            "x_um": float(points[cell, 0]),
            "y_um": float(points[cell, 1]),
        }
        for side in (-1, 1):
            nodes, moves, terms, _ = traced[side]
            positions, sampled, length = _sample_points(
                nodes[a, : moves[a] + 1], settings.profile_spacing_um
            )
            if side > 0:
                positions, sampled = positions[1:], sampled[1:]
            query_anchor.append(np.full(len(positions), a))
            query_position.append(side * positions)
            query_points.append(sampled)
            name = "in" if side < 0 else "out"
            row[f"termination_{name}"] = TERMINATIONS[terms[a]]
            row[f"length_{name}_um"] = length
        rows.append(row)
    anchor_table = pd.DataFrame(rows)
    query_anchor = np.concatenate(query_anchor)
    query_position = np.concatenate(query_position)
    query_points = np.concatenate(query_points)
    raise_if_cancelled()

    found = neighborhoods(graph, query_points)
    raise_if_cancelled()
    valid = np.array([r is not None for r in found])
    sizes = np.array([0 if r is None else len(r) for r in found])
    query_of_cell = np.repeat(np.arange(len(found)), sizes)
    members = (
        np.concatenate([r for r in found if r is not None])
        if valid.any()
        else np.zeros(0, dtype=np.int64)
    )
    class_counts = np.zeros((len(found), len(class_names)), dtype=np.int64)
    np.add.at(class_counts, (query_of_cell, labels[members]), 1)
    profiles = pd.DataFrame(
        {
            "slide_id": slide_id,
            "anchor": query_anchor.astype(np.int64),
            "position_um": query_position,
            "x_um": query_points[:, 0],
            "y_um": query_points[:, 1],
            "neighborhood_valid": valid,
            "neighborhood_size": sizes,
        }
    )
    for index, name in enumerate(class_names):
        profiles[f"n_{name}"] = class_counts[:, index]

    # Per anchor and side, the union of the sampled neighborhoods (each cell once).
    side_of_query = np.where(query_position <= 0, 0, 1)
    n_anchor, n_cell = len(anchors), len(code)
    key = np.unique(
        (query_anchor[query_of_cell] * 2 + side_of_query[query_of_cell]).astype(
            np.int64
        )
        * n_cell
        + members
    )
    union_row, union_cell = key // n_cell, key % n_cell
    incidence = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack([union_row, np.arange(len(union_cell))])),
        torch.ones(len(union_cell), dtype=torch.float64),
        (2 * n_anchor, len(union_cell)),
    ).coalesce()

    def side_counts(codes: torch.Tensor) -> dict[str, np.ndarray]:
        """(P, n_union) codes at the union cells -> (P, n_anchor) count arrays."""
        indicators = torch.stack(
            [codes == _TARGET, codes != _BASE, torch.ones_like(codes, dtype=torch.bool)]
        ).double()
        summed = torch.sparse.mm(
            incidence, indicators.reshape(-1, indicators.shape[-1]).T
        ).T.reshape(3, codes.shape[0], n_anchor, 2)
        return {
            f"{kind}_{side}": np.rint(summed[j, :, :, s].numpy()).astype(np.int64)
            for j, kind in enumerate(("k", "nb", "n"))
            for s, side in enumerate(("in", "out"))
        }

    code_t = torch.as_tensor(code)
    union_t = torch.as_tensor(union_cell)
    for name, values in side_counts(code_t[union_t][None]).items():
        anchor_table[name] = values[0]

    generator = torch.Generator().manual_seed(settings.seed + 1)
    finite = np.isfinite(layer)
    compartments = {
        "all": [
            np.flatnonzero(finite & (layer <= 0)),
            np.flatnonzero(finite & (layer > 0)),
        ]
    }
    compartments["nb"] = [c[code[c] != _BASE] for c in compartments["all"]]
    compartments["nbg"] = [np.flatnonzero(code != _BASE)]
    n_perm = settings.n_permutations
    null: dict[str, Any] = {
        "slide_id": slide_id,
        "anchor": np.tile(np.arange(n_anchor), n_perm),
        "permutation": np.repeat(np.arange(n_perm), n_anchor),
    }
    for variant in NULL_VARIANTS:
        permuted = code_t[None].repeat(n_perm, 1)
        for members_of in compartments[variant]:
            members_of = torch.as_tensor(members_of)
            order = torch.argsort(
                torch.rand(n_perm, len(members_of), generator=generator), dim=1
            )
            permuted[:, members_of] = code_t[members_of][order]
        counts = side_counts(permuted[:, union_t])
        null[f"k_in_{variant}"] = counts["k_in"].ravel()
        null[f"k_out_{variant}"] = counts["k_out"].ravel()
        raise_if_cancelled()
    return {
        "anchors": anchor_table,
        "null": pd.DataFrame(null),
        "profiles": profiles,
    }


# --------------------------------------------------------------------------- cohort stage
def _smoothed(k: pd.Series, n: pd.Series) -> pd.Series:
    return (k.astype(float) + 0.5) / (n.astype(float) + 1.0)


def local_scores(
    anchors: pd.DataFrame,
    k_in: pd.Series | None = None,
    k_out: pd.Series | None = None,
    *,
    min_cells: int = 5,
) -> pd.DataFrame:
    """Local I/E/D scores and validity of each anchor (optionally for permuted counts)."""
    k_in = anchors["k_in"] if k_in is None else k_in
    k_out = anchors["k_out"] if k_out is None else k_out
    p_in = _smoothed(k_in, anchors["nb_in"])
    p_out = _smoothed(k_out, anchors["nb_out"])
    return pd.DataFrame(
        {
            "I_score": _smoothed(k_in, anchors["n_in"]),
            "E_score": p_out / (p_in + p_out),
            "D_score": 1.0 - np.maximum(p_in, p_out),
            "valid": (anchors["nb_in"] >= min_cells) & (anchors["nb_out"] >= min_cells),
        },
        index=anchors.index,
    )


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    cumulative = np.cumsum(weights)
    return float(
        values[min(np.searchsorted(cumulative, q * cumulative[-1]), len(values) - 1)]
    )


def ied_thresholds(
    anchors: pd.DataFrame,
    null: pd.DataFrame,
    patient_of_slide: Mapping[str, str],
    settings: ThresholdSettings,
) -> dict[str, Any]:
    """tau_I, tau_E and tau_D from the pooled null, equal weight per patient."""
    merged = null.merge(
        anchors[["slide_id", "anchor", "nb_in", "nb_out", "n_in"]],
        on=["slide_id", "anchor"],
    )
    within = local_scores(
        merged, merged["k_in_all"], merged["k_out_all"], min_cells=settings.min_cells
    )
    whole = local_scores(
        merged, merged["k_in_nbg"], merged["k_out_nbg"], min_cells=settings.min_cells
    )
    keep = within["valid"].to_numpy()
    if not keep.any():
        raise ValueError("No anchor has enough non-base cells on both sides.")
    codes, patients = pd.factorize(merged["slide_id"].map(patient_of_slide)[keep])
    per_patient = np.bincount(codes)
    spec = {
        "tau_I": (within["I_score"], settings.q_high),
        "tau_E": (whole["E_score"], settings.q_high),
        "tau_D": (whole["D_score"], settings.q_mid),
    }
    weights = 1.0 / per_patient[codes]
    ordered = {}
    for name, (values, _) in spec.items():
        x = values.to_numpy(float)[keep]
        order = np.argsort(x, kind="stable")
        ordered[name] = (x[order], order)
    out: dict[str, Any] = {
        name: _weighted_quantile(ordered[name][0], weights[ordered[name][1]], q)
        for name, (_, q) in spec.items()
    }
    rng = np.random.default_rng(settings.seed)
    boots: dict[str, list[float]] = {name: [] for name in spec}
    for _ in range(settings.n_boot):
        w = np.bincount(
            rng.integers(0, len(patients), len(patients)), minlength=len(patients)
        )
        w = w[codes] * weights
        for name, (_, q) in spec.items():
            boots[name].append(
                _weighted_quantile(ordered[name][0], w[ordered[name][1]], q)
            )
    for name in spec:
        out[f"{name}_ci"] = (
            [float(v) for v in np.percentile(boots[name], [2.5, 97.5])]
            if settings.n_boot
            else None
        )
    out.update(
        {
            "source": "null",
            "null_I": "all",
            "null_E_D": "nbg",
            "q_high": settings.q_high,
            "q_mid": settings.q_mid,
            "min_cells": settings.min_cells,
            "n_boot": settings.n_boot,
            "n_patients": int(len(patients)),
            "n_slides": int(merged.loc[keep, "slide_id"].nunique()),
        }
    )
    return out


def classify(scores: pd.DataFrame, thresholds: Mapping[str, Any]) -> pd.Series:
    """I, then E (outward side not immune-scarce), then D, else M; U if invalid."""
    if thresholds["tau_E"] <= 0.5:
        # Only then does E_score > tau_E imply p_out > p_in, so p_out = 1 - D_score.
        raise ValueError("tau_E must exceed 0.5.")
    i_score, e_score, d_score = (scores[f"{x}_score"] for x in "IED")
    labels = np.select(
        [
            i_score > thresholds["tau_I"],
            (e_score > thresholds["tau_E"]) & (d_score <= thresholds["tau_D"]),
            d_score > thresholds["tau_D"],
        ],
        ["I", "E", "D"],
        "M",
    )
    return pd.Series(np.where(scores["valid"], labels, "U"), index=scores.index)


def _majority(frame: pd.DataFrame, has: pd.Series) -> np.ndarray:
    columns = [f"global_{c}_label" for c in LABELS]
    majority = np.array(LABELS)[frame[columns].to_numpy().argmax(1)]
    return np.where(has, majority, "U")


def slide_summary(labelled: pd.DataFrame) -> pd.DataFrame:
    """Global-IED per slide: mean local scores and label fractions of determinate anchors.

    global_I/D_score average all determinate anchors; global_E_score averages
    determinate non-D anchors (NaN if none), since with no target cell on
    either side the smoothed E_score carries no gradient information.
    global_<X>_label is the fraction of determinate anchors labelled X and
    global_label the most frequent label.
    """
    total = labelled.groupby("slide_id").size()
    determinate = labelled[labelled["label"] != "U"]
    by_slide = determinate.groupby("slide_id")
    out = pd.DataFrame(index=total.index)
    out["global_I_score"] = by_slide["I_score"].mean()
    out["global_E_score"] = (
        determinate[determinate["label"] != "D"].groupby("slide_id")["E_score"].mean()
    )
    out["global_D_score"] = by_slide["D_score"].mean()
    fractions = (
        by_slide["label"]
        .value_counts(normalize=True)
        .unstack()
        .reindex(index=total.index, columns=list(LABELS))
    )
    for c in LABELS:
        out[f"global_{c}_label"] = fractions[c]
    out["n_anchors"] = total
    out["n_determinate"] = by_slide.size().reindex(total.index).fillna(0).astype(int)
    has = out["n_determinate"] > 0
    out.loc[has, [f"global_{c}_label" for c in LABELS]] = out.loc[
        has, [f"global_{c}_label" for c in LABELS]
    ].fillna(0.0)
    out["global_label"] = _majority(out, has)
    return out.rename_axis("slide_id").reset_index()


def patient_summary(
    slides: pd.DataFrame, patient_of_slide: Mapping[str, str]
) -> pd.DataFrame:
    """Equal-weight mean of the Global-IED slide values over each patient's slides."""
    used = slides[slides["n_determinate"] > 0].assign(
        patient=lambda d: d["slide_id"].map(patient_of_slide)
    )
    columns = [f"global_{x}_score" for x in "IED"] + [
        f"global_{c}_label" for c in LABELS
    ]
    out = used.groupby("patient")[columns].mean()
    out["global_label"] = _majority(out, pd.Series(True, index=out.index))
    out["n_slides"] = used.groupby("patient").size()
    out["n_determinate"] = used.groupby("patient")["n_determinate"].sum()
    return out.reset_index()


def load_patient_map(path: Path | None, slide_ids: list[str]) -> dict[str, str]:
    """slide_id -> patient; every slide is its own patient when no map is given."""
    if path is None:
        return {slide: slide for slide in slide_ids}
    table = pd.read_csv(path, dtype=str)
    missing = {"slide_id", "patient"} - set(table.columns)
    if missing:
        raise ValueError(
            f"The patient map needs columns slide_id and patient; missing {sorted(missing)}."
        )
    if table["slide_id"].duplicated().any():
        raise ValueError("The patient map lists a slide_id more than once.")
    mapping = dict(zip(table["slide_id"], table["patient"], strict=True))
    unmapped = sorted(set(slide_ids) - set(mapping))
    if unmapped:
        raise ValueError(f"The patient map has no patient for slides: {unmapped[:5]}.")
    return {slide: mapping[slide] for slide in slide_ids}


THRESHOLD_NAMES = ("tau_I", "tau_E", "tau_D")


def load_thresholds(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as stream:
        fixed = json.load(stream)
    if not isinstance(fixed, dict):
        raise ValueError("The thresholds file must contain a JSON object.")
    for name in THRESHOLD_NAMES:
        value = fixed.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"The thresholds file needs a finite numeric {name!r}.")
    if fixed["tau_E"] <= 0.5:
        raise ValueError("tau_E must exceed 0.5.")
    return {
        **{name: float(fixed[name]) for name in THRESHOLD_NAMES},
        "source": str(path),
    }


def _read_csv(path: URIPath) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as stream:
        return pd.read_csv(stream)


def _write_csv(frame: pd.DataFrame, path: URIPath) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False)


def iedp_cohort(
    results_dir: URIPath,
    slide_ids: list[str],
    settings: ThresholdSettings,
    *,
    patient_map: Path | None = None,
    thresholds: Path | None = None,
) -> dict[str, Any]:
    """Calibrate thresholds over all profiled slides, label every anchor, summarise.

    Writes thresholds.json, anchor_labels.csv, slide_summary.csv and
    patient_summary.csv under iedp-outputs-csv/.
    """
    root = results_dir / "iedp-outputs-csv"
    anchors = pd.concat(
        [_read_csv(root / "anchors" / f"{s}.csv") for s in slide_ids], ignore_index=True
    )
    anchors["slide_id"] = anchors["slide_id"].astype(str)
    patients = load_patient_map(patient_map, slide_ids)
    if thresholds is None:
        null = pd.concat(
            [_read_csv(root / "null" / f"{s}.csv") for s in slide_ids],
            ignore_index=True,
        )
        null["slide_id"] = null["slide_id"].astype(str)
        calibrated = ied_thresholds(anchors, null, patients, settings)
    else:
        calibrated = {**load_thresholds(thresholds), "min_cells": settings.min_cells}
    scores = local_scores(anchors, min_cells=settings.min_cells)
    labelled = pd.concat(
        [anchors[["slide_id", "anchor", "cell_index", "x_um", "y_um"]], scores], axis=1
    )
    labelled["label"] = classify(scores, calibrated)
    slides = slide_summary(labelled)
    slides.insert(1, "patient", slides["slide_id"].map(patients))
    per_patient = patient_summary(slides, patients)
    with critical_section("saving IED-Profiling cohort outputs"):
        with (root / "thresholds.json").open("w", encoding="utf-8") as stream:
            json.dump(calibrated, stream, indent=2)
        _write_csv(labelled, root / "anchor_labels.csv")
        _write_csv(slides, root / "slide_summary.csv")
        _write_csv(per_patient, root / "patient_summary.csv")
    return calibrated


# --------------------------------------------------------------------------- per-slide IO
def _reuse(
    manifest_path: URIPath,
    outputs: Mapping[str, URIPath],
    signature: Mapping[str, Any],
    slide_id: str,
) -> dict[str, int] | None:
    if not (manifest_path.exists() or any(p.exists() for p in outputs.values())):
        return None
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as stream:
                metadata = json.load(stream)
        except json.JSONDecodeError:
            metadata = None
        if (
            isinstance(metadata, dict)
            and metadata.get("status") == "complete"
            and metadata.get("signature") == signature
            and isinstance(metadata.get("counts"), dict)
            and isinstance(metadata.get("output_sha256"), dict)
            and all(
                path.exists() and _sha256(path) == metadata["output_sha256"].get(kind)
                for kind, path in outputs.items()
            )
        ):
            _logger.info("Reusing complete IED-Profiling outputs for %s.", slide_id)
            return {k: int(v) for k, v in metadata["counts"].items()}
    raise ValueError(
        f"IED-Profiling outputs for {slide_id} are incomplete or do not match the "
        "inputs/settings; pass --overwrite to recompute them."
    )


def iedp_slide(
    results_dir: URIPath,
    slide_id: str,
    mpp: float,
    settings: IedpSettings,
    *,
    overwrite: bool = False,
    device: str = "cpu",
) -> dict[str, int]:
    """Profile one slide and publish complete, resumable per-slide CSV outputs."""
    cells_path = results_dir / "hplot-outputs-csv" / "cells" / f"{slide_id}.csv"
    if not cells_path.exists():
        raise ValueError(f"H-Plot cells not found for {slide_id}: {cells_path}")
    root = results_dir / "iedp-outputs-csv"
    outputs = {kind: root / kind / f"{slide_id}.csv" for kind in _OUTPUT_KINDS}
    manifest_path = root / "metadata" / f"{slide_id}.json"
    signature = {
        "algorithm": _ALGORITHM,
        "hplot_cells_sha256": _sha256(cells_path),
        "mpp": mpp,
        "settings": asdict(settings),
    }
    signature["settings"]["target_types"] = list(settings.target_types)
    if not overwrite:
        reused = _reuse(manifest_path, outputs, signature, slide_id)
        if reused is not None:
            return reused

    with cells_path.open("r", encoding="utf-8") as stream:
        cells = pd.read_csv(stream)
    tables = profile_cells(cells, mpp, settings, slide_id=slide_id, device=device)
    profiles = tables["profiles"]
    counts = {
        "anchors": len(tables["anchors"]),
        "profile_points": len(profiles),
        "invalid_profile_points": int((~profiles["neighborhood_valid"]).sum()),
    }
    with tempfile.TemporaryDirectory(prefix="wsinsight-iedp-") as temporary:
        folder = Path(temporary)
        for kind, table in tables.items():
            table.to_csv(folder / f"{kind}.csv", index=False)
        raise_if_cancelled()
        hashes = {kind: _sha256(folder / f"{kind}.csv") for kind in outputs}
        for path in (*outputs.values(), manifest_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        with critical_section(f"saving IED-Profiling outputs for {slide_id}"):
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
