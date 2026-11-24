"""Node-level (cell) composition (ncomp) generation for WSInsight.

Here ``n`` stands for *node* — the 0-simplex of the Delaunay triangulation.
``ncomp`` is the cell-level member of WSInsight's simplicial composition
family (``ncomp`` / ``ecomp`` / ``tcomp`` for nodes / edges / triads).

For each cell, compute the cell-type composition of its k-hop graph
neighborhood built via Delaunay triangulation — the same graph construction
used by H-Plot, ``ecomp``, and ``tcomp``.

Outputs
-------
Per slide
    ``<results_dir>/ncomp-outputs-csv/<slide_id>.csv`` (``.csv.gz`` with
    ``compression="gzip"``), or ``<results_dir>/ncomp-outputs-h5ad/<slide_id>.h5ad``
    with ``output_format="h5ad"`` (see :mod:`.comp_io` for the AnnData layout)
    One row per target cell with columns:
        center_x, center_y, cell_type,
        neighborhood_size, ncomp_count_<type…>, ncomp_prop_<type…>
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List
from typing import Mapping

import numpy as np
import pandas as pd
from tqdm import tqdm

from .. import errors
from ..cancel import cancellable_as_completed
from ..cancel import critical_section
from ..uri_path import URIPath
from ..wsi import _validate_wsi_directory
from ..wsi import get_avg_mpp
from .comp_io import check_format
from .comp_io import find_comp_output
from .comp_io import output_dir
from .comp_io import write_comp_output
from .graph_cache import get_or_build_delaunay
from .insight_helpers import compute_cell_center_points
from .insight_helpers import delaunay_triangulation
from .insight_helpers import k_hop_neighbors
from .insight_helpers import make_short_ids

_logger = logging.getLogger(__name__)

_WORKER_STEPS = [
    "load CSV",
    "cell centers",
    "triangulate",
    "k-hop nbrs",
    "nhood comp.",
    "save outputs",
]
_STEP_LABEL_W = 12  # pad postfix so tqdm bar geometry stays stable across steps


def _worker(
    wsi_path: URIPath,
    model_output_csv: URIPath,
    results_dir: URIPath,
    max_neighbor_distance_um: float,
    ncomp_k: int,
    slide_mpp_lookup: Mapping[str, float] | None = None,
    overwrite: bool = False,
    graph_cache_dir: Path | URIPath | None = None,
    pbar_position: int = 1,
    display_id: str | None = None,
    compression: str = "none",
    output_format: str = "csv",
) -> tuple[str, dict | None]:
    """Process a single slide to compute per-cell neighborhood composition."""

    slide_id = wsi_path.stem
    existing = find_comp_output(results_dir, "ncomp", slide_id, output_format)
    if not overwrite and existing is not None:
        return slide_id, True

    desc = display_id or slide_id
    inner = tqdm(
        total=len(_WORKER_STEPS),
        desc=desc,
        position=pbar_position,
        leave=False,
        dynamic_ncols=True,
        # Steps are heterogeneous (load CSV is ms; k-hop neighbors is
        # seconds-to-minutes), so the default rate/ETA fields would lie.
        # Show only what we actually know: percent, fraction, elapsed,
        # current step name (set via set_postfix_str).
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n}/{total} [{elapsed} {postfix}]",
    )

    def _step(name: str) -> None:
        inner.set_postfix_str(f"{name:<{_STEP_LABEL_W}}")
        inner.update(1)

    # --- MPP resolution (µm → px) -------------------------------------------
    mpp = None
    if slide_mpp_lookup:
        mpp = slide_mpp_lookup.get(slide_id) or slide_mpp_lookup.get(str(wsi_path))
    if mpp is None:
        mpp = get_avg_mpp(wsi_path)
    max_neighbor_distance_px = max_neighbor_distance_um / mpp

    # --- Load CSV -----------------------------------------------------------
    try:
        with model_output_csv.open("r", encoding="utf-8") as fp:
            nodes_df = pd.read_csv(fp)
    except Exception as exc:
        _logger.warning("Failed to load CSV for %s: %s", slide_id, exc)
        inner.close()
        return slide_id, None
    _step("load CSV")

    prob_columns = [c for c in nodes_df.columns if c.startswith("prob_")]
    if not prob_columns:
        inner.close()
        return slide_id, None

    # Assign a cell type label to each cell via argmax over prob columns
    predicted_labels = nodes_df[prob_columns].idxmax(axis=1)
    # Strip "prob_" prefix to get plain type names (e.g. "tumor", "lymphocyte")
    nodes_df["cell_type"] = predicted_labels.str.removeprefix("prob_")

    nodes_df = compute_cell_center_points(nodes_df)
    _step("cell centers")

    centers = nodes_df[["center_x", "center_y"]].values
    if graph_cache_dir is not None:
        edges_df = get_or_build_delaunay(
            graph_cache_dir, slide_id, centers, mpp, max_neighbor_distance_px
        )
    else:
        edges_df = delaunay_triangulation(centers, max_neighbor_distance_px)
    _step("triangulate")

    if "source" not in edges_df.columns or "target" not in edges_df.columns:
        inner.close()
        return slide_id, None

    _neighbor_lists, _A, Mk = k_hop_neighbors(len(nodes_df), edges_df, ncomp_k)
    _step("k-hop nbrs")

    # --- Vectorised neighborhood aggregation via sparse @ one-hot -----------
    # Mk has self-loops on its diagonal; subtract them to exclude self from the
    # neighborhood. We keep types in alphabetical order to match cache layout.
    from scipy.sparse import csr_matrix as _csr

    all_types = [c.removeprefix("prob_") for c in prob_columns]
    type_to_col = {t: i for i, t in enumerate(all_types)}
    N_cells = len(nodes_df)
    cell_type_array = nodes_df["cell_type"].to_numpy()
    type_idx = np.fromiter(
        (type_to_col[t] for t in cell_type_array),
        count=N_cells,
        dtype=np.int64,
    )

    onehot = _csr(
        (
            np.ones(N_cells, dtype=np.float32),
            (np.arange(N_cells, dtype=np.int64), type_idx),
        ),
        shape=(N_cells, len(all_types)),
    )

    # A_k: k-hop reachability with zero diagonal (exclude self).
    A_k = Mk.copy().astype(np.float32)
    A_k.setdiag(0)
    A_k.eliminate_zeros()

    counts_mat = (A_k @ onehot).toarray().astype(np.float64)
    ncomp_sizes_arr = counts_mat.sum(axis=1)
    _step("nhood comp.")

    # --- Build per-cell DataFrame -------------------------------------------
    denom = np.where(ncomp_sizes_arr > 0, ncomp_sizes_arr, np.nan)

    per_cell_data: dict[str, list | np.ndarray] = {
        "center_x": nodes_df["center_x"].to_numpy().astype(np.int64),
        "center_y": nodes_df["center_y"].to_numpy().astype(np.int64),
        "cell_type": cell_type_array,
        "neighborhood_size": ncomp_sizes_arr.astype(np.int64),
    }
    for j, t in enumerate(all_types):
        counts = counts_mat[:, j]
        per_cell_data[f"neighborhood_{t}_count"] = counts
        per_cell_data[f"neighborhood_{t}_prop"] = counts / denom

    per_cell_df = pd.DataFrame(per_cell_data)

    # --- Save ---------------------------------------------------------------
    with critical_section(f"saving ncomp output for {slide_id}"):
        write_comp_output(
            per_cell_df, results_dir, "ncomp", slide_id, output_format, compression
        )
    _step("save outputs")

    inner.close()
    return slide_id, True


def ncomp_generation(
    wsi_dir: str | Path | URIPath | None,
    slide_paths: List[URIPath] | None,
    results_dir: URIPath,
    max_neighbor_distance_um: float = 25.0,
    ncomp_k: int = 2,
    num_workers: int = 8,
    slide_mpp_lookup: Mapping[str, float] | None = None,
    overwrite: bool = False,
    compression: str = "none",
    output_format: str = "csv",
) -> list[str]:
    """Compute neighborhood composition for WSInsight outputs and persist CSVs.

    Parameters
    ----------
    wsi_dir:
        Directory of whole slide images (used for MPP lookup and slide enumeration).
    slide_paths:
        Explicit list of slide URIPaths.  Required when *wsi_dir* is ``None``.
    results_dir:
        Root results directory; must contain a ``model-outputs-csv/`` subdirectory.
    max_neighbor_distance_um:
        Maximum edge length in µm for the Delaunay graph.
    ncomp_k:
        Number of hops that define the neighborhood radius.
    num_workers:
        Number of slides to process concurrently.
    slide_mpp_lookup:
        Optional pre-computed slide-id → µm/px mapping (avoids reading WSIs).
    overwrite:
        When ``False``, skip slides whose output already exists in the
        requested format (plain and gzip CSV count as the same format).
    compression:
        ``"none"`` writes ``<slide_id>.csv``; ``"gzip"`` writes
        ``<slide_id>.csv.gz``.
    output_format:
        ``"csv"`` (default) or ``"h5ad"``.  *compression* must be ``"none"``
        for ``"h5ad"``.

    Returns
    -------
    list[str]
        Slide IDs that failed to process.
    """

    def _as_uri_path(p: str | Path | URIPath | None) -> URIPath | None:
        if p is None:
            return None
        return p if isinstance(p, URIPath) else URIPath(str(p))

    results_dir = _as_uri_path(results_dir)  # type: ignore[assignment]
    if results_dir is None:
        raise ValueError("results_dir must be provided")
    output_format, compression = check_format(output_format, compression)
    if not results_dir.exists():
        raise errors.ResultsDirectoryNotFound(results_dir)

    wsi_dir_path = _as_uri_path(wsi_dir)
    if wsi_dir_path is not None and not wsi_dir_path.exists():
        raise errors.WholeSlideImageDirectoryNotFound(
            f"directory not found: {wsi_dir_path}"
        )

    if slide_paths is not None:
        normalized = [
            p if isinstance(p, URIPath) else URIPath(str(p)) for p in slide_paths
        ]
    elif wsi_dir_path is not None:
        normalized = [p for p in wsi_dir_path.iterdir() if p.is_file()]
    else:
        raise ValueError("slide_paths must be provided when wsi_dir is None")

    if not normalized:
        context = wsi_dir_path or "provided slide paths"
        raise errors.WholeSlideImagesNotFound(context)

    if wsi_dir_path is not None:
        _validate_wsi_directory(wsi_dir_path)
    else:
        stems = [p.stem for p in normalized]
        if len(stems) != len(set(stems)):
            raise errors.DuplicateFilePrefixesFound(
                "A slide with the same prefix but different extensions has been found"
            )

    slide_paths = normalized

    model_output_dir = results_dir / "model-outputs-csv"
    model_output_dir.mkdir(parents=True, exist_ok=True)

    output_dir(results_dir, "ncomp", output_format).mkdir(parents=True, exist_ok=True)

    graph_cache_dir = results_dir / "graphs"
    graph_cache_dir.mkdir(parents=True, exist_ok=True)

    failed_generation: list[str] = []
    jobs = []
    for wsi_path in slide_paths:
        model_output_csv = model_output_dir / wsi_path.with_suffix(".csv").name
        if not model_output_csv.exists():
            failed_generation.append(wsi_path.stem)
            continue
        jobs.append((wsi_path, model_output_csv))

    if not jobs:
        return failed_generation

    short_ids = make_short_ids([wsi_path.stem for wsi_path, _ in jobs])

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futures = {
            ex.submit(
                _worker,
                wsi_path,
                model_output_csv,
                results_dir,
                max_neighbor_distance_um,
                ncomp_k,
                slide_mpp_lookup,
                overwrite,
                graph_cache_dir,
                (i % num_workers) + 1,
                display_id=short_ids.get(wsi_path.stem, wsi_path.stem),
                compression=compression,
                output_format=output_format,
            ): wsi_path.stem
            for i, (wsi_path, model_output_csv) in enumerate(jobs)
        }
        outer = tqdm(
            total=len(futures),
            desc="Slides",
            position=0,
            leave=True,
            unit="slide",
            dynamic_ncols=True,
        )
        for f in cancellable_as_completed(futures, ex):
            slide_id, ok = f.result()
            if not ok:
                failed_generation.append(slide_id)
            outer.update(1)
        outer.close()

    return failed_generation
