"""Standalone CLI for neighborhood composition (ncomp) analysis over WSInsight outputs.

For each cell, ``wsinsight ncomp``
builds a Delaunay graph, computes k-hop neighbors, and records the cell-type
composition of each cell's local neighborhood.  The same graph construction
is used by ``wsinsight hplot``; ``ncomp`` differs in that analysis is per-cell
rather than per-layer.
"""

from __future__ import annotations

import math
import re

import click

from ..insightlib.insight_helpers import build_slide_mpp_lookup
from ..insightlib.ncomp_generation import ncomp_generation
from ..uri_path import URIPath
from ..uri_path import URIPathType
from ._meta import write_runtime_metadata
from ._paths import default_storage_kwargs
from ._paths import ensure_input_directory
from ._paths import list_analysis_slides

_STORAGE_KWARGS = default_storage_kwargs()


# ---------------------------------------------------------------------------
# Shared CLI helpers (mirrored from cli/hplot.py)
# ---------------------------------------------------------------------------


def _coerce_number(token: str) -> int | float | str:
    """Convert CLI token to int/float when possible, otherwise lowercase text."""
    t = token.strip()
    if re.fullmatch(r"[+-]?\d+", t):
        try:
            return int(t)
        except ValueError:
            pass
    try:
        x = float(t)
        if math.isfinite(x):
            return x
    except ValueError:
        pass
    return t.lower()


def _csv_to_list(
    _: click.Context, __: click.Parameter, value: str | list[str] | None
) -> list[int | float | str]:
    if value is None:
        return []
    tokens = (
        value
        if isinstance(value, list)
        else [x for x in re.split(r"[,\s]+", str(value).strip()) if x]
    )
    return [_coerce_number(str(x)) for x in tokens]


# ---------------------------------------------------------------------------
# Click command
# ---------------------------------------------------------------------------


@click.command()
@click.option(
    "-o",
    "--results-dir",
    type=URIPathType(exists=True, **_STORAGE_KWARGS),
    required=True,
    help=(
        "Directory holding WSInsight inference outputs.  Must contain a "
        "``model-outputs-csv/`` subdirectory produced by ``wsinsight infer`` or "
        "``wsinsight run``."
    ),
)
@click.option(
    "--max-neighbor-distance",
    "ncomp_max_neighbor_distance",
    default=25.0,
    type=click.FloatRange(min=0),
    show_default=True,
    help="Maximum distance (µm) between neighboring cells in the Delaunay graph.",
)
@click.option(
    "--k",
    "ncomp_k",
    default=2,
    type=click.IntRange(min=1),
    show_default=True,
    help="Number of hops that define the neighborhood radius (k-hop).",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    show_default=True,
    help="Recompute and overwrite existing per-slide ncomp outputs.",
)
@click.option(
    "--num-workers",
    default=8,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of slides to process concurrently.",
)
@click.option(
    "--compression",
    "ncomp_compression",
    type=click.Choice(["none", "gzip"], case_sensitive=False),
    default="none",
    show_default=True,
    help=(
        "Compression for CSV outputs (csv format only): 'none' writes <slide_id>.csv, "
        "'gzip' writes <slide_id>.csv.gz. Existing "
        "outputs in either format are skipped unless --overwrite is given."
    ),
)
@click.option(
    "--format",
    "ncomp_format",
    type=click.Choice(["csv", "h5ad"], case_sensitive=False),
    default="csv",
    show_default=True,
    help=(
        "Per-slide output format: 'csv' writes ncomp-outputs-csv/<slide_id>.csv[.gz]; "
        "'h5ad' writes ncomp-outputs-h5ad/<slide_id>.h5ad (AnnData: X = neighborhood "
        "proportions, layers['counts'] = counts, obs = remaining columns)."
    ),
)
def ncomp(
    *,
    results_dir: URIPath,
    ncomp_max_neighbor_distance: float = 25.0,
    ncomp_k: int = 2,
    overwrite: bool = False,
    num_workers: int = 8,
    ncomp_compression: str = "none",
    ncomp_format: str = "csv",
) -> None:
    """Compute neighborhood composition for each cell in WSInsight inference outputs.

    For every cell (cell type determined by the highest ``prob_*`` score),
    the k-hop Delaunay graph neighbors are collected and the proportion of each
    cell type in that neighborhood is recorded.

    \b
    Outputs written to <results-dir>/:
      ncomp-outputs-csv/<slide_id>.csv[.gz]   (--format csv)
      ncomp-outputs-h5ad/<slide_id>.h5ad   (--format h5ad)
                                         per-cell neighborhood composition
    """

    if ncomp_format.lower() == "h5ad" and ncomp_compression.lower() != "none":
        raise click.UsageError("--compression is only supported with --format csv.")
    ensure_input_directory(results_dir, "--results-dir")
    slide_paths = list_analysis_slides(results_dir)

    model_output_dir = results_dir / "model-outputs-csv"
    if not model_output_dir.exists():
        raise click.ClickException(
            "The 'model-outputs-csv' directory was not found in the results directory. "
            "Run 'wsinsight infer' or 'wsinsight run' first."
        )

    click.secho("\nRunning neighborhood composition (ncomp) analysis.\n", fg="green")

    failed = ncomp_generation(
        wsi_dir=None,
        slide_paths=slide_paths,
        results_dir=results_dir,
        max_neighbor_distance_um=ncomp_max_neighbor_distance,
        ncomp_k=ncomp_k,
        num_workers=num_workers,
        slide_mpp_lookup=build_slide_mpp_lookup(results_dir),
        overwrite=overwrite,
        compression=ncomp_compression,
        output_format=ncomp_format,
    )

    if failed:
        click.secho(f"\nncomp failed for {len(failed)} slide(s):", fg="yellow")
        click.secho("\n".join(failed), fg="yellow")
    else:
        click.secho("\nncomp completed successfully.\n", fg="green")

    write_runtime_metadata(
        results_dir,
        "ncomp",
        params=click.get_current_context().params,
    )
